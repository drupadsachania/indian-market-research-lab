# Data-source availability assessment

Probed 2026-11-08 (Sunday) with **one request per URL**, sequential, 2-second gaps, and a normal
browser User-Agent. No login, cookie tricks or CAPTCHA handling. Every file was opened and
checked to be real data, not an HTML error page. The machine-readable version is
`config/sources.yaml`, loaded into the `sources` table.

| Source | What was tested | Result | Verdict |
|---|---|---|---|
| NSE archives | `nsearchives.nseindia.com/content/indices/ind_close_all_DDMMYYYY.csv` | 200, 167 index rows for 06-11-2026: broad, sectoral, thematic, **India VIX**, **G-Sec indices**, plus P/E, P/B, dividend yield | **automatable** |
| NSE archives | UDiFF CM bhavcopy `content/cm/BhavCopy_NSE_CM_0_0_0_YYYYMMDD_F_0000.csv.zip` | 200, 3,715 instruments (equities, ETFs, SGBs) with ISIN, OHLC, volume, value, trades | **automatable** |
| NSE robots.txt | | `Allow: /`, disallows only `/market-data-test` | ok |
| BSE | UDiFF bhavcopy `bseindia.com/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_YYYYMMDD_F_0000.CSV` | 200, 5,059 rows, same UDiFF schema as NSE | **automatable**, rate-limited |
| BSE corporate announcements API (probed 2026-12-20) | `api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w` | **HTTP 403 Access Denied** (Akamai WAF) | **blocked**: will not circumvent |
| BSE corporate announcements RSS (probed 2026-12-20) | `www.bseindia.com/data/xml/announcements.xml` | 200, 30-item live rolling RSS (`dd-Mon-yyyy HH:MM:SS` IST, scrip code, PDF links) | **automatable** (`bse_announcements`) |
| BSE exchange notices RSS (probed 2026-12-20) | `www.bseindia.com/data/xml/notices.xml` | 200, live rolling RSS | **automatable** (`bse_notices`) |
| BSE financial results RSS (probed 2026-12-20) | `www.bseindia.com/Data/XML/FinancialResultsFeed.aspx` | 200, live rolling RSS | **automatable** (probed) |
| NSE archives (probed 2026-11-14) | PR archive `archives/equities/bhavcopy/pr/PR{DDMMYY}.zip` | 200 on 2021-11-09, 2023-01-02, 2024-04-01, 2025-07-01, 2026-11-12. Contains `bc` (corporate actions with ex-dates, dividend amounts as text) on every date, and `mcap` (issue size, market cap per security) only from 2024-04-01 (absent 2023-01-02) | **automatable** (`nse_pr_archive`) |
| BSE robots.txt | | not present (returns the home page) | treat conservatively |
| AMFI | `amfiindia.com/spages/NAVAll.txt` | 200, 18,239 lines, latest NAV for every scheme (code, ISINs, plan, option, NAV, date) | **automatable** |
| AMFI robots.txt | | disallows only /admin, /login, /search | ok |
| RBI website | `rbi.org.in/robots.txt` | **HTTP 418 "Unauthorised Access"** for scripted requests | **blocked**: will not circumvent. Manual download if needed |
| RBI DBIE | `data.rbi.org.in` | 200, JavaScript app shell | **to investigate** for official export files |
| FBIL (G-sec valuations, benchmark rates) | home page | loads Google reCAPTCHA | **manual only** |
| SEBI | robots.txt | allows crawling (only js/css excluded) | to probe specific datasets (Phase 2) |
| CCIL | robots.txt | `Disallow:` (empty) | to probe specific datasets |
| MOSPI | robots.txt | not present | to probe; check for an official API |
| NSDL FPI monitor | robots.txt | not present | to probe FPI flow reports |

## Not tested yet
NSE F&O bhavcopy and options data, NSE IPO and corporate-action files, SEBI offer documents
(DRHP/RHP), CPI/WPI/GDP/IIP releases, PMI (published by a private provider, likely
not freely redistributable), crude, gold and US Treasury yields (need a non-Indian official source,
e.g. the US Treasury's yield-curve CSV). Each gets the same one-request probe before any loader
is written.

## Known limitations
* Bhavcopy prices are **unadjusted**. Corporate actions (splits, bonuses, dividends) must be
  applied from a corporate-action source before computing long-horizon returns.
* Index closes are price indices unless the file says TRI. Total-return series must be
  sourced separately.
* A file existing for a date doesn't prove the date was a full trading session. Holidays come
  from a calendar, not inferred from missing files.
