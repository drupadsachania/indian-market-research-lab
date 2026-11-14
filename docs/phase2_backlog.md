# Phase 2 backlog: finish all historical data before any analysis

Decision (2026-11-08, user): Phase 3 starts only when Phase 2 is complete, because analysis must be
holistic. Each item below was probed with a real request unless marked otherwise.

| # | Dataset | Source (verified) | Size / effort | Status |
|---|---|---|---|---|
| 1 | Index closes (34 instruments: broad, sector, thematic, G-Sec, VIX) | NSE `ind_close_all` | 1,235 files, 18 MB | ✅ done, 5 years, 41,327 bars |
| 2 | Stocks + ETFs + SGBs: OHLC, volume, value, trades | NSE bhavcopy: legacy ≤ 5 Jul 2024, UDiFF ≥ 5 Jul 2024 | ~1,240 files, ~150 MB zipped | ✅ done: 3.22 M bars, 5 years, cross-format check identical (2,625 securities) |
| 3 | Corporate actions (splits, bonuses, dividends) | Splits/bonuses: NSE's published previous close. Dividends and all actions: NSE PR archive `bc` file | 1,239 PR files (2026-11-14) | ✅ dividends loaded (7,895) and used for total returns |
| 4 | Delivery % per security | NSE `MTO_DDMMYYYY.DAT` | ~1,235 files, ~60 min | automatable. Fetch after #2 |
| 5 | Mutual-fund NAV history (all schemes) | AMFI `DownloadNAVHistoryReport_Po.aspx` (date range) | ~1 GB text for 5 years, ~60 monthly requests | automatable. Needs a range fetcher |
| 6 | Indian factors (MKT, SMB, HML, WML) | IIM Ahmedabad CSVs (release 2025-12) | 3 small files | automatable, stored by vintage |
| 7 | US Treasury yield curve | home.treasury.gov yearly CSV | 6 requests | automatable. Needs the yearly fetcher |
| 8 | F&O EOD (futures, options, OI) | NSE F&O UDiFF bhavcopy (legacy format not probed) | ~1.3 MB/day: about 0.8 GB (UDiFF period) to 1.6 GB (5 years); ~40k contracts/day | automatable. **Needs your go-ahead (size)** |
| 9 | NSE holiday calendar | 70 weekday 404s are evidence. Official list = NSE yearly circulars | manual entry from circulars | needs a decision: manual entry vs evidence-only |
| 10 | IPO records | Listing date and listing-day prices derivable from bhavcopy (first appearance of an ISIN). NSE `EQUITY_L.csv` security master to probe. Issue price, subscription and anchor data: **no automatable official source found yet** (NSE pages use undocumented APIs; SEBI offer documents are PDFs) | — | partial via bhavcopy. The rest is open |
| 11 | Macro: CPI, WPI, IIP, GDP | MoSPI (API to investigate), Office of Economic Adviser for WPI | — | to investigate |
| 12 | RBI repo rate and policy, G-sec yields | RBI website blocks scripts (418); FBIL has CAPTCHA | — | manual, or NSE G-Sec indices as proxy (already loaded) |
| 13 | USD/INR, Brent crude | FRED unreachable (connection resets); alternatives to find | — | to investigate |
| 14 | FPI / institutional flows | NSDL FPI monitor | — | to investigate |
| 15 | Gold and silver | Gold/silver ETF and SGB prices arrive with #2 | none | derived from #2 |
| 16 | BSE bhavcopy | BSE UDiFF (same schema as NSE) | ~1,235 files | low priority (BSE-only listings) |
| — | PMI | Private provider (S&P Global); likely not freely redistributable | — | expected unavailable; will be reported as such |

Estimated remaining effort for Phase 2: about 2 sprints, dominated by #2–#5 loaders and polite
backfills (each ~60 min of requests, run in the background).
