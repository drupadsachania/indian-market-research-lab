//! Reads the same config/settings.yaml, sources.yaml and market_holidays.yaml as the Python side.

use anyhow::{Context, Result, bail};
use chrono::{FixedOffset, NaiveDate, Utc};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
struct SettingsFile {
    paths: Paths,
    http: Http,
}

#[derive(Deserialize)]
struct Paths {
    raw: String,
    logs: String,
}

#[derive(Deserialize, Clone)]
pub struct Http {
    pub min_seconds_between_requests: f64,
    pub timeout_seconds: u64,
    pub max_attempts: u32,
    pub retry_wait_seconds: u64,
    pub user_agent: String,
    pub max_consecutive_misses: u32,
}

#[derive(Deserialize)]
struct HolidayFile {
    #[serde(default)]
    nse_equity: Vec<NaiveDate>,
}

pub struct Settings {
    pub root: PathBuf,
    pub raw_dir: PathBuf,
    pub logs_dir: PathBuf,
    pub http: Http,
    pub holidays: Vec<NaiveDate>,
}

/// India Standard Time, UTC+05:30 (no DST), so no tz database is needed.
pub fn ist() -> FixedOffset {
    FixedOffset::east_opt(5 * 3600 + 30 * 60).unwrap()
}

impl Settings {
    pub fn load(root: &Path) -> Result<Self> {
        let path = root.join("config/settings.yaml");
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let f: SettingsFile = serde_yaml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        let hol_path = root.join("config/market_holidays.yaml");
        let holidays = match std::fs::read_to_string(&hol_path) {
            Ok(t) => serde_yaml::from_str::<HolidayFile>(&t)
                .with_context(|| format!("parsing {}", hol_path.display()))?
                .nse_equity,
            Err(_) => Vec::new(),
        };
        if f.http.max_attempts == 0 || f.http.min_seconds_between_requests < 1.0 || f.http.max_consecutive_misses == 0 {
            bail!("http settings too aggressive: need max_attempts >= 1 and >= 1 s between requests");
        }
        Ok(Self {
            root: root.to_path_buf(),
            raw_dir: root.join(&f.paths.raw),
            logs_dir: root.join(&f.paths.logs),
            http: f.http,
            holidays,
        })
    }

    pub fn today_ist(&self) -> NaiveDate {
        Utc::now().with_timezone(&ist()).date_naive()
    }
}

#[derive(Deserialize)]
struct SourcesFile {
    sources: Vec<Source>,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Source {
    pub id: String,
    pub url: String,
    pub status: String,
    #[serde(default)]
    pub expect_prefix: Option<String>,
    /// First / last date the URL template is known to exist (from probes); outside it, no request.
    #[serde(default)]
    pub valid_from: Option<NaiveDate>,
    #[serde(default)]
    pub valid_to: Option<NaiveDate>,
    /// Snapshot sources (feeds without a per-date URL) can be fetched together by group, e.g. "news".
    #[serde(default)]
    pub group: Option<String>,
}

impl Source {
    pub fn load(root: &Path, id: &str) -> Result<Self> {
        let path = root.join("config/sources.yaml");
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let f: SourcesFile = serde_yaml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        let s = f.sources.into_iter().find(|s| s.id == id).with_context(|| format!("source {id} not in registry"))?;
        if s.status != "automatable" {
            bail!("source {id} has status {:?}; only 'automatable' sources may be fetched", s.status);
        }
        Ok(s)
    }

    /// Every automatable source in a group (blocked or manual sources in the group are skipped).
    pub fn load_group(root: &Path, group: &str) -> Result<Vec<Self>> {
        let path = root.join("config/sources.yaml");
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let f: SourcesFile = serde_yaml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        Ok(f.sources.into_iter()
            .filter(|s| s.group.as_deref() == Some(group) && s.status == "automatable")
            .collect())
    }

    pub fn url_for(&self, d: NaiveDate) -> String {
        self.url
            .replace("{DDMMYYYY}", &d.format("%d%m%Y").to_string())
            .replace("{DDMMYY}", &d.format("%d%m%y").to_string())
            .replace("{YYYYMMDD}", &d.format("%Y%m%d").to_string())
            .replace("{YYYY}", &d.format("%Y").to_string())
            .replace("{MON}", &d.format("%b").to_string().to_uppercase())
            .replace("{DD}", &d.format("%d").to_string())
    }

    /// URL for a date-range source ({FROM_DD-MON-YYYY} / {TO_DD-MON-YYYY}, e.g. 25-May-2026).
    pub fn url_for_range(&self, from: NaiveDate, to: NaiveDate) -> String {
        self.url
            .replace("{FROM_DD-MON-YYYY}", &from.format("%d-%b-%Y").to_string())
            .replace("{TO_DD-MON-YYYY}", &to.format("%d-%b-%Y").to_string())
    }

    pub fn is_range_template(&self) -> bool {
        self.url.contains("{FROM_DD-MON-YYYY}") && self.url.contains("{TO_DD-MON-YYYY}")
    }

    /// Clip a requested range to the dates this source's URL template covers.
    pub fn clip(&self, from: NaiveDate, to: NaiveDate) -> Option<(NaiveDate, NaiveDate)> {
        let f = self.valid_from.map_or(from, |v| from.max(v));
        let t = self.valid_to.map_or(to, |v| to.min(v));
        (f <= t).then_some((f, t))
    }

    /// The daily fetcher only handles per-date URL templates.
    pub fn is_daily_template(&self) -> bool {
        ["{DDMMYYYY}", "{DDMMYY}", "{YYYYMMDD}", "{DD}"].iter().any(|t| self.url.contains(t))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_templates_expand() {
        let s = Source { id: "x".into(), status: "automatable".into(), expect_prefix: None,
                         url: "https://h/a_{DDMMYYYY}_{YYYYMMDD}.csv".into(), valid_from: None, valid_to: None, group: None };
        let d = NaiveDate::from_ymd_opt(2026, 11, 6).unwrap();
        assert_eq!(s.url_for(d), "https://h/a_06112026_20261106.csv");
        let legacy = Source { url: "https://h/EQUITIES/{YYYY}/{MON}/cm{DD}{MON}{YYYY}bhav.csv.zip".into(), ..s };
        let d2 = NaiveDate::from_ymd_opt(2021, 11, 8).unwrap();
        assert_eq!(legacy.url_for(d2), "https://h/EQUITIES/2021/NOV/cm08NOV2021bhav.csv.zip");
        let pr = Source { url: "https://h/pr/PR{DDMMYY}.zip".into(), ..legacy };
        assert_eq!(pr.url_for(d2), "https://h/pr/PR081121.zip");
        let rng = Source { url: "https://h/r.aspx?frmdt={FROM_DD-MON-YYYY}&todt={TO_DD-MON-YYYY}".into(), ..pr.clone() };
        assert!(rng.is_range_template() && !rng.is_daily_template());
        assert_eq!(rng.url_for_range(d2, NaiveDate::from_ymd_opt(2021, 12, 8).unwrap()),
                   "https://h/r.aspx?frmdt=08-Nov-2021&todt=08-Dec-2021");
        assert!(pr.is_daily_template());
    }

    #[test]
    fn validity_window_clips_requests() {
        let d = |s: &str| NaiveDate::parse_from_str(s, "%Y-%m-%d").unwrap();
        let s = Source { id: "x".into(), status: "automatable".into(), expect_prefix: None, url: "u".into(),
                         valid_from: Some(d("2024-07-05")), valid_to: None, group: None };
        assert_eq!(s.clip(d("2021-11-08"), d("2026-11-06")), Some((d("2024-07-05"), d("2026-11-06"))));
        assert_eq!(s.clip(d("2021-11-08"), d("2023-01-01")), None);
    }

    #[test]
    fn news_group_loads_snapshot_sources_only() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let g = Source::load_group(&root, "news").unwrap();
        assert!(g.len() >= 5, "news group has {} sources", g.len());
        assert!(g.iter().all(|s| !s.is_daily_template() && s.status == "automatable"));
    }

    #[test]
    fn real_config_loads_and_blocked_sources_are_refused() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let st = Settings::load(&root).unwrap();
        assert!(st.http.min_seconds_between_requests >= 1.0);
        assert!(Source::load(&root, "nse_index_close").is_ok());
        let err = Source::load(&root, "rbi_website").unwrap_err().to_string();
        assert!(err.contains("blocked"), "{err}");
    }
}
