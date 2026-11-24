//! imrl-fetch: downloads public end-of-day files politely, archives them immutably under
//! storage/raw/, and appends one JSON line per attempt to storage/raw/_manifests/fetch_manifest.jsonl.
//! It never writes the database. `imrl register-raw` (Python) imports the manifest.

mod archive;
mod config;
mod fetch;

use anyhow::{Context, Result};
use chrono::{Datelike, NaiveDate, Utc, Weekday};
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Parser)]
#[command(name = "imrl-fetch", about = "Indian Market Research Lab: polite data fetcher")]
struct Cli {
    /// Repository root (contains config/ and storage/)
    #[arg(long, default_value = ".")]
    root: PathBuf,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Fetch a per-trading-day source from config/sources.yaml, e.g. --source nse_cm_bhavcopy
    Daily {
        /// Source id (must be 'automatable' and have a per-date URL template)
        #[arg(long)]
        source: String,
        /// Single trading date, YYYY-MM-DD (default: today in IST)
        #[arg(long, conflicts_with_all = ["from", "to"])]
        date: Option<NaiveDate>,
        /// Start of an inclusive backfill range, YYYY-MM-DD
        #[arg(long, requires = "to")]
        from: Option<NaiveDate>,
        /// End of an inclusive backfill range, YYYY-MM-DD
        #[arg(long, requires = "from")]
        to: Option<NaiveDate>,
        /// Fetch again even if this date was already archived
        #[arg(long)]
        force: bool,
        /// Also request Saturdays/Sundays: special sessions (Muhurat, budget-day trading) can fall on weekends
        #[arg(long)]
        allow_weekend: bool,
    },
    /// Fetch a date-RANGE source (e.g. AMFI NAV history) in chunks, newest chunk first.
    /// Each chunk is one request; its manifest target_date is the chunk's last day.
    Range {
        #[arg(long)]
        source: String,
        #[arg(long)]
        from: NaiveDate,
        #[arg(long)]
        to: NaiveDate,
        /// Calendar days per request
        #[arg(long, default_value_t = 31)]
        chunk_days: i64,
        /// Fetch a chunk again even if its end date was already archived
        #[arg(long)]
        force: bool,
    },
    /// Fetch the CURRENT content of feed-like sources (no per-date URL), e.g. --group news.
    /// Each run archives the bytes once; identical content is recorded as a duplicate, not stored again.
    Snapshot {
        /// Source id(s); repeatable
        #[arg(long)]
        source: Vec<String>,
        /// Every automatable source with this `group` in config/sources.yaml
        #[arg(long)]
        group: Option<String>,
    },
}

/// Dates in [from, to] that could be trading days: weekdays (or every day with `allow_weekend`)
/// not listed as holidays.
pub fn candidate_dates(from: NaiveDate, to: NaiveDate, holidays: &[NaiveDate], allow_weekend: bool) -> Vec<NaiveDate> {
    from.iter_days()
        .take_while(|d| *d <= to)
        .filter(|d| (allow_weekend || !matches!(d.weekday(), Weekday::Sat | Weekday::Sun)) && !holidays.contains(d))
        .collect()
}

/// [from, to] split into consecutive inclusive chunks of at most `days` calendar days.
pub fn range_chunks(from: NaiveDate, to: NaiveDate, days: i64) -> Vec<(NaiveDate, NaiveDate)> {
    let mut out = Vec::new();
    let mut a = from;
    while a <= to {
        let b = (a + chrono::Duration::days(days - 1)).min(to);
        out.push((a, b));
        a = b + chrono::Duration::days(1);
    }
    out
}

/// Trips after `limit` consecutive attempts that produced no file. Any archived file resets it.
pub struct MissBreaker {
    pub limit: u32,
    run: u32,
}

impl MissBreaker {
    pub fn new(limit: u32) -> Self {
        Self { limit, run: 0 }
    }
    /// Returns true when the run must stop.
    pub fn observe(&mut self, outcome: &str) -> bool {
        if outcome == "archived" || outcome == "duplicate_content" {
            self.run = 0;
        } else {
            self.run += 1;
        }
        self.run >= self.limit
    }
}

fn run(cli: Cli) -> Result<bool> {
    let settings = config::Settings::load(&cli.root)?;
    let _guard = archive::init_logging(&settings)?;
    match cli.cmd {
        Cmd::Daily { source, date, from, to, force, allow_weekend } => {
            let source = config::Source::load(&cli.root, &source)?;
            anyhow::ensure!(source.is_daily_template(),
                "source {} has no per-date URL template; it needs a different fetcher", source.id);
            let today = settings.today_ist();
            let (from, to) = match (date, from, to) {
                (Some(d), _, _) => (d, d),
                (None, Some(f), Some(t)) => (f, t),
                _ => (today, today),
            };
            anyhow::ensure!(from <= to, "--from must not be after --to");
            anyhow::ensure!(to <= today, "cannot fetch a date after today ({today})");
            let Some((from, to)) = source.clip(from, to) else {
                tracing::info!(source = %source.id, "requested range is outside this source's valid dates; nothing to do");
                return Ok(true);
            };
            // newest first: if a run stops early, the most recent history is already secured
            let mut dates = candidate_dates(from, to, &settings.holidays, allow_weekend);
            dates.reverse();
            tracing::info!(source = %source.id, from = %from, to = %to, candidates = dates.len(), "fetch run");
            let mut manifest = archive::Manifest::open(&settings)?;
            let mut client = fetch::PoliteClient::new(&settings)?;
            let mut breaker = MissBreaker::new(settings.http.max_consecutive_misses);
            let (mut failures, mut skipped) = (0usize, 0usize);
            for d in dates {
                if !force && manifest.has_archived(&source.id, d) {
                    skipped += 1;
                    continue;
                }
                let url = source.url_for(d);
                let outcome = client.get(&url);
                let ev = archive::record(&settings, &mut manifest, &source, d, &url, outcome, Utc::now())
                    .with_context(|| format!("recording {url}"))?;
                if ev.outcome == "failed" || ev.outcome == "invalid_content" {
                    failures += 1;
                }
                if breaker.observe(&ev.outcome) {
                    tracing::error!(date = %d, misses = breaker.limit,
                        "circuit breaker: consecutive dates without a file; stopping this run");
                    return Ok(false);
                }
            }
            tracing::info!(skipped_already_archived = skipped, failures, "fetch run finished");
            Ok(failures == 0)
        }
        Cmd::Range { source, from, to, chunk_days, force } => {
            let source = config::Source::load(&cli.root, &source)?;
            anyhow::ensure!(source.is_range_template(), "source {} has no date-range URL template", source.id);
            anyhow::ensure!(from <= to && chunk_days >= 1, "need --from <= --to and --chunk-days >= 1");
            anyhow::ensure!(to <= settings.today_ist(), "cannot fetch beyond today");
            let chunks = range_chunks(from, to, chunk_days);
            tracing::info!(source = %source.id, from = %from, to = %to, chunks = chunks.len(), "range fetch run");
            let mut manifest = archive::Manifest::open(&settings)?;
            let mut client = fetch::PoliteClient::new(&settings)?;
            let mut failures = 0usize;
            for (a, b) in chunks.into_iter().rev() {
                if !force && manifest.has_archived(&source.id, b) {
                    continue;
                }
                let url = source.url_for_range(a, b);
                let outcome = client.get(&url);
                let ev = archive::record(&settings, &mut manifest, &source, b, &url, outcome, Utc::now())
                    .with_context(|| format!("recording {url}"))?;
                if ev.outcome != "archived" && ev.outcome != "duplicate_content" {
                    failures += 1;
                }
            }
            tracing::info!(failures, "range fetch run finished");
            Ok(failures == 0)
        }
        Cmd::Snapshot { source, group } => {
            let mut sources = Vec::new();
            for id in &source {
                sources.push(config::Source::load(&cli.root, id)?);
            }
            if let Some(g) = &group {
                sources.extend(config::Source::load_group(&cli.root, g)?);
            }
            anyhow::ensure!(!sources.is_empty(), "nothing to fetch: give --source or a --group with automatable sources");
            for s in &sources {
                anyhow::ensure!(!s.is_daily_template(), "source {} has a per-date URL template; use `daily`", s.id);
            }
            let today = settings.today_ist();
            tracing::info!(sources = sources.len(), "snapshot run");
            let mut manifest = archive::Manifest::open(&settings)?;
            let mut client = fetch::PoliteClient::new(&settings)?;
            let mut failures = 0usize;
            // one failing source never stops the others
            for s in &sources {
                let outcome = client.get(&s.url);
                let ev = archive::record(&settings, &mut manifest, s, today, &s.url, outcome, Utc::now())
                    .with_context(|| format!("recording {}", s.url))?;
                if ev.outcome == "failed" || ev.outcome == "invalid_content" || ev.outcome == "not_published" {
                    failures += 1;
                    tracing::warn!(source = %s.id, outcome = %ev.outcome, detail = ?ev.detail, "snapshot source failed");
                }
            }
            tracing::info!(failures, "snapshot run finished");
            Ok(failures == 0)
        }
    }
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1), // some dates failed; already logged and in the manifest
        Err(e) => {
            eprintln!("imrl-fetch: {e:#}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(s: &str) -> NaiveDate {
        NaiveDate::parse_from_str(s, "%Y-%m-%d").unwrap()
    }

    #[test]
    fn weekends_and_holidays_are_never_requested() {
        // 2026-11-06 Fri, 07 Sat, 08 Sun, 09 Mon, 10 Tue
        let got = candidate_dates(d("2026-11-06"), d("2026-11-10"), &[d("2026-11-10")], false);
        assert_eq!(got, vec![d("2026-11-06"), d("2026-11-09")]);
        let special = candidate_dates(d("2026-11-08"), d("2026-11-08"), &[], true); // Muhurat on a Sunday
        assert_eq!(special, vec![d("2026-11-08")]);
    }

    #[test]
    fn range_chunks_cover_without_gaps_or_overlap() {
        let c = range_chunks(d("2026-05-25"), d("2026-07-10"), 31);
        assert_eq!(c, vec![(d("2026-05-25"), d("2026-06-24")), (d("2026-06-25"), d("2026-07-10"))]);
        assert_eq!(range_chunks(d("2026-01-01"), d("2026-01-01"), 31), vec![(d("2026-01-01"), d("2026-01-01"))]);
    }

    #[test]
    fn breaker_trips_on_consecutive_misses_only() {
        let mut b = MissBreaker::new(3);
        assert!(!b.observe("not_published"));   // a holiday
        assert!(!b.observe("archived"));        // resets
        assert!(!b.observe("failed"));
        assert!(!b.observe("not_published"));
        assert!(b.observe("failed"));           // 3 in a row: stop
    }
}
