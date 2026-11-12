//! Immutable raw archive + append-only manifest. The layout must match python/imrl/storage.py:
//!   storage/raw/<source_id>/<YYYY>/<YYYY-MM-DD of retrieval, UTC>/<sha256[:12]>_<original name>

use crate::config::{Settings, Source, ist};
use crate::fetch::Outcome;
use anyhow::{Context, Result, bail};
use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Event {
    pub event_id: String,
    pub source_id: String,
    pub target_date: NaiveDate,
    pub url: String,
    pub outcome: String, // archived | duplicate_content | not_published | invalid_content | failed
    pub http_status: Option<u16>,
    pub file_id: Option<String>,
    pub original_name: Option<String>,
    pub local_path: Option<String>, // relative to repo root, '/' separators
    pub size_bytes: Option<u64>,
    pub content_type: Option<String>,
    pub retrieved_at_utc: String,   // naive UTC, ISO-8601, seconds
    pub detail: Option<String>,
    pub fetcher_version: String,
}

pub struct Manifest {
    path: PathBuf,
    archived: HashSet<(String, NaiveDate)>,
    by_hash: HashMap<String, String>, // file_id -> local_path
}

impl Manifest {
    pub fn path(settings: &Settings) -> PathBuf {
        settings.raw_dir.join("_manifests").join("fetch_manifest.jsonl")
    }

    pub fn open(settings: &Settings) -> Result<Self> {
        let path = Self::path(settings);
        std::fs::create_dir_all(path.parent().unwrap())?;
        let mut m = Self { path: path.clone(), archived: HashSet::new(), by_hash: HashMap::new() };
        if path.exists() {
            for (i, line) in BufReader::new(File::open(&path)?).lines().enumerate() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let ev: Event = serde_json::from_str(&line)
                    .with_context(|| format!("{} line {}: corrupt manifest entry", path.display(), i + 1))?;
                m.note(&ev);
            }
        }
        Ok(m)
    }

    fn note(&mut self, ev: &Event) {
        if ev.outcome == "archived" || ev.outcome == "duplicate_content" {
            self.archived.insert((ev.source_id.clone(), ev.target_date));
            if let (Some(h), Some(p)) = (&ev.file_id, &ev.local_path) {
                self.by_hash.insert(h.clone(), p.clone());
            }
        }
    }

    pub fn has_archived(&self, source_id: &str, d: NaiveDate) -> bool {
        self.archived.contains(&(source_id.to_owned(), d))
    }

    pub fn append(&mut self, ev: &Event) -> Result<()> {
        let mut f = OpenOptions::new().create(true).append(true).open(&self.path)?;
        // one write call per line: appends from two concurrent fetchers can't interleave mid-line
        let line = format!("{}\n", serde_json::to_string(ev)?);
        f.write_all(line.as_bytes())?;
        f.sync_data()?;
        self.note(ev);
        Ok(())
    }
}

pub fn sha256_hex(data: &[u8]) -> String {
    let d = Sha256::digest(data);
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// Reject HTML error pages and anything that does not start with the expected header.
pub fn validate_content(body: &[u8], expect_prefix: Option<&str>) -> Result<(), String> {
    let head = String::from_utf8_lossy(&body[..body.len().min(512)]);
    let head = head.trim_start_matches('\u{feff}').trim_start();
    if body.is_empty() {
        return Err("empty body".into());
    }
    if head.to_ascii_lowercase().starts_with("<!doctype") || head.to_ascii_lowercase().starts_with("<html") {
        return Err("HTML page instead of a data file".into());
    }
    if let Some(p) = expect_prefix {
        if !head.starts_with(p) {
            return Err(format!("unexpected header (expected it to start with {p:?})"));
        }
    }
    Ok(())
}

fn safe_name(name: &str) -> String {
    name.chars().map(|c| if c.is_ascii_alphanumeric() || "._-".contains(c) { c } else { '_' }).collect()
}

/// Write bytes into the archive exactly once. Never overwrites: exclusive create + read-only.
pub fn store(raw_dir: &Path, root: &Path, source_id: &str, name: &str, body: &[u8],
             retrieved: DateTime<Utc>) -> Result<(String, String)> {
    let file_id = sha256_hex(body);
    let day = retrieved.date_naive();
    let rel_dir = PathBuf::from(source_id).join(day.format("%Y").to_string()).join(day.to_string());
    let dest = raw_dir.join(&rel_dir).join(format!("{}_{}", &file_id[..12], safe_name(name)));
    std::fs::create_dir_all(dest.parent().unwrap())?;
    match OpenOptions::new().write(true).create_new(true).open(&dest) {
        Ok(mut f) => {
            f.write_all(body)?;
            f.sync_all()?;
            drop(f);
            let mut perms = std::fs::metadata(&dest)?.permissions();
            perms.set_readonly(true);
            std::fs::set_permissions(&dest, perms)?;
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            if sha256_hex(&std::fs::read(&dest)?) != file_id {
                bail!("refusing to overwrite different content at {}", dest.display());
            }
        }
        Err(e) => return Err(e.into()),
    }
    let rel = dest.strip_prefix(root).unwrap_or(&dest).to_string_lossy().replace('\\', "/");
    Ok((file_id, rel))
}

pub fn record(settings: &Settings, manifest: &mut Manifest, source: &Source, target: NaiveDate,
              url: &str, outcome: Outcome, retrieved: DateTime<Utc>) -> Result<Event> {
    let ts = retrieved.format("%Y-%m-%dT%H:%M:%S").to_string();
    let event_id = sha256_hex(format!("{}|{}|{}|{}", source.id, target, url, retrieved.timestamp_nanos_opt().unwrap_or(0)).as_bytes())[..32].to_string();
    let name = url.rsplit('/').next().unwrap_or("download").to_string();
    let mut ev = Event {
        event_id, source_id: source.id.clone(), target_date: target, url: url.to_owned(),
        outcome: String::new(), http_status: None, file_id: None, original_name: None, local_path: None,
        size_bytes: None, content_type: None, retrieved_at_utc: ts, detail: None,
        fetcher_version: env!("CARGO_PKG_VERSION").into(),
    };
    match outcome {
        Outcome::Ok { status, content_type, body } => {
            ev.http_status = Some(status);
            ev.content_type = content_type;
            match validate_content(&body, source.expect_prefix.as_deref()) {
                Err(why) => {
                    ev.outcome = "invalid_content".into();
                    ev.detail = Some(why);
                }
                Ok(()) => {
                    let hash = sha256_hex(&body);
                    if let Some(existing) = manifest.by_hash.get(&hash).cloned() {
                        ev.outcome = "duplicate_content".into();
                        ev.local_path = Some(existing);
                    } else {
                        let (_, rel) = store(&settings.raw_dir, &settings.root, &source.id, &name, &body, retrieved)?;
                        ev.outcome = "archived".into();
                        ev.local_path = Some(rel);
                    }
                    ev.file_id = Some(hash);
                    ev.original_name = Some(name);
                    ev.size_bytes = Some(body.len() as u64);
                }
            }
        }
        Outcome::Http { status } => {
            ev.http_status = Some(status);
            ev.outcome = if status == 404 { "not_published".into() } else { "failed".into() };
            ev.detail = Some(if status == 404 {
                "no file for this date (holiday, or not yet published)".into()
            } else {
                format!("HTTP {status}")
            });
        }
        Outcome::Network(e) => {
            ev.outcome = "failed".into();
            ev.detail = Some(e);
        }
    }
    manifest.append(&ev)?;
    tracing::info!(date = %target, outcome = %ev.outcome, http = ?ev.http_status, bytes = ?ev.size_bytes, "recorded");
    Ok(ev)
}

/// JSON-lines log in storage/logs/imrl-fetch-YYYY-MM-DD.jsonl (IST date) plus a console summary.
pub fn init_logging(settings: &Settings) -> Result<()> {
    use tracing_subscriber::filter::LevelFilter;
    use tracing_subscriber::prelude::*;
    std::fs::create_dir_all(&settings.logs_dir)?;
    let day = Utc::now().with_timezone(&ist()).date_naive();
    let file = OpenOptions::new().create(true).append(true)
        .open(settings.logs_dir.join(format!("imrl-fetch-{day}.jsonl")))?;
    tracing_subscriber::registry()
        // INFO and above only: the HTTP stack emits very chatty DEBUG/TRACE events
        .with(tracing_subscriber::fmt::layer().json().with_writer(Mutex::new(file)).with_filter(LevelFilter::INFO))
        .with(tracing_subscriber::fmt::layer().with_target(false).without_time()
            .with_writer(std::io::stderr).with_filter(LevelFilter::INFO))
        .try_init()
        .ok();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("imrl-fetch-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn sha256_matches_known_vector() {
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    #[test]
    fn html_and_wrong_headers_are_rejected() {
        let p = Some("Index Name,Index Date");
        assert!(validate_content(b"Index Name,Index Date,Open\n", p).is_ok());
        assert!(validate_content(b"\xef\xbb\xbfIndex Name,Index Date\n", p).is_ok()); // UTF-8 BOM
        assert!(validate_content(b"<!DOCTYPE html><html>blocked</html>", p).is_err());
        assert!(validate_content(b"Symbol,Date\n", p).is_err());
        assert!(validate_content(b"", None).is_err());
    }

    #[test]
    fn store_is_exclusive_readonly_and_idempotent() {
        let root = tmpdir("store");
        let raw = root.join("storage/raw");
        let t = DateTime::parse_from_rfc3339("2026-11-08T05:00:00Z").unwrap().with_timezone(&Utc);
        let (id, rel) = store(&raw, &root, "nse_index_close", "a b.csv", b"x,y\n", t).unwrap();
        assert_eq!(rel, format!("storage/raw/nse_index_close/2026/2026-11-08/{}_a_b.csv", &id[..12]));
        let full = root.join(&rel);
        assert!(std::fs::metadata(&full).unwrap().permissions().readonly());
        assert_eq!(store(&raw, &root, "nse_index_close", "a b.csv", b"x,y\n", t).unwrap().1, rel); // same bytes: ok
        let mut perms = std::fs::metadata(&full).unwrap().permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        perms.set_readonly(false);
        std::fs::set_permissions(&full, perms).unwrap();
        std::fs::write(&full, b"tampered").unwrap();
        assert!(store(&raw, &root, "nse_index_close", "a b.csv", b"x,y\n", t).is_err()); // never overwrites
    }

    #[test]
    fn manifest_round_trip_marks_dates_archived() {
        let root = tmpdir("manifest");
        std::fs::create_dir_all(root.join("config")).unwrap();
        let st = Settings { root: root.clone(), raw_dir: root.join("storage/raw"), logs_dir: root.join("logs"),
                            http: crate::config::Http { min_seconds_between_requests: 3.0, timeout_seconds: 5,
                                                        max_attempts: 1, retry_wait_seconds: 1, user_agent: "t".into(),
                                                        max_consecutive_misses: 5 },
                            holidays: vec![] };
        let src = Source { id: "nse_index_close".into(), url: "https://h/f_{DDMMYYYY}.csv".into(),
                           status: "automatable".into(), expect_prefix: Some("A,B".into()),
                           valid_from: None, valid_to: None, group: None };
        let d1 = NaiveDate::from_ymd_opt(2026, 11, 6).unwrap();
        let d2 = NaiveDate::from_ymd_opt(2026, 11, 5).unwrap();
        let mut m = Manifest::open(&st).unwrap();
        let ok = Outcome::Ok { status: 200, content_type: None, body: b"A,B\n1,2\n".to_vec() };
        assert_eq!(record(&st, &mut m, &src, d1, "u1", ok, Utc::now()).unwrap().outcome, "archived");
        let html = Outcome::Ok { status: 200, content_type: None, body: b"<html>no</html>".to_vec() };
        assert_eq!(record(&st, &mut m, &src, d2, "u2", html, Utc::now()).unwrap().outcome, "invalid_content");
        let missing = Outcome::Http { status: 404 };
        assert_eq!(record(&st, &mut m, &src, d2, "u2", missing, Utc::now()).unwrap().outcome, "not_published");
        let reopened = Manifest::open(&st).unwrap();
        assert!(reopened.has_archived("nse_index_close", d1));
        assert!(!reopened.has_archived("nse_index_close", d2));
    }
}
