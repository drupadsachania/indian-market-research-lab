# Year-end study, 1 January 2027

Data to 24 Dec 2026 (28-31 Dec were never fetched). Test rules were locked before any result: [PROTOCOL.md](PROTOCOL.md). Openings and results: `ledger.jsonl`.

## Answer

**With daily data we can forecast how much a stock will move, not which way or which stock will win.** Build on the range forecaster. Its history
holds up, its live version was broken and is now fixed, and neural nets make it slightly better. Machine-learning stock picking and range-based position
sizing did not pass.

| Question | Method | Result | Verdict |
|---|---|---|---|
| Is the 26 Dec range forecaster real? | Independent rewrite | Error on results days 28.99% lower with the results calendar (reported 28.85%); price formula 2.75% better than the baseline (reported 2.83%); no look-ahead found | **Confirmed** |
| Do neural nets improve it? (C1) | Average of formula and two nets, sealed 2018-21, 921 sessions | Error 1.33% lower, t 5.7 (needed 0.5%, t 3) | **Passed** |
| Can linear models or trees pick stocks? (H30) | Ridge, boosted trees, blend; 52 months, 2017-21 | Net excess -0.4%, +2.1%, +2.0% a year; t -0.08, 0.46, 0.40 (needed 2.0) | **Failed**, holdout closed |
| Does sizing by forecast range steady a portfolio? (H31) | Weights by 1 / forecast, 2018-21 | Volatility 6.2% lower (needed 10%); no better than a plain 21-day average range | **Failed**, holdout closed |

Benjamini-Hochberg at q = 0.10 over the four sealed tests (R1, R2, R3, C1): R1, R2 and C1 pass; R3 (evening filings) does not.

## How far to trust each result

* **Range forecaster.** It confirms that results days are rough and measures by how much: about 40% more range than the price formula
  expects on the day of a results meeting, and 51% more on the session after it. It says nothing about direction.
* **Neural nets.** The gain was positive every year (0.6% to 2.6%), largest in 2020. The recurrent net alone is worse than the formula. The nets have not been
  tested together with the results calendar, so they are not in the live forecast.
* **Stock picking.** "Not shown", not "impossible": the test could reliably detect only about 13-15% a year. A simple average of momentum, low
  volatility and closeness to the 52-week high, included only as a yardstick, earned +9.5% a year net (t 1.85) in the same months. That is below the bar,
  was not a registered candidate, and cannot be promoted after the fact. It could be registered for forward tracking.
* **Sizing.** Nearly all of the lower volatility came from holding less of the stocks that move most with the market.
* The 2022-26 stock data is not fully clean: single signals were scored on it earlier, and the 2026 review looked at 2026 momentum, low-volatility and size spreads
  (my request; logged).

## What was fixed

| Live-forecast problem | Now |
|---|---|
| "Results due next session" never raised (0 of 97 stocks on 4 Nov 2026) | 97 of 97 flagged; on those stocks error is 20% below the price-only forecast that day |
| Forecast for 28 Dec dated 25 Dec, a holiday | Holiday list for 2026 and 2027; stops if a year is not covered |
| Missing past sessions ignored | Refuses and names the missing dates |
| Late forecasts accepted | Refused after 09:15 IST, checked again just before saving |
| Model refitted nightly, unlike the tested recipe | Refits on fixed dates every 63 sessions |
| Silent when nothing was written | Clear message, and the daily script ends with an error code |
| 3.0 GB of memory | 1.8 GB, identical inputs |

The historical evaluation is unchanged: inputs and forecasts are identical to the old code on the samples compared.

## 2026 in brief (price only, to 24 Dec; details in [year/year_2026.md](year/year_2026.md))

* Nifty 50 -3.25%, the only falling year of 2016-2026. Nifty 500 -0.87%, Midcap 150 +0.08%, Smallcap 250 +7.13%.
* Of 840 liquid stocks 41% rose; the median fell 8.5%.
* March -11.3% and November +13.4% were the second-worst and second-best of 133 months.
* Pharma +38.5%, IT -16.6%.
* 34% of stock-days around results had at least twice the normal range, against 6% of others.

## Open items

1. Fetch 28 Dec onward; live forecasts refuse to run until then.
2. Six special sessions are missing from the stock data (12 Nov 2023, 20 Jan, 2 Mar and 18 May 2024, 1 Feb 2025, 1 Feb 2026). Returns across them are
   slightly wrong: compounding overstates 2026 by 1.3 points for the median stock. None falls in 2015-2021.
3. Nothing schedules the daily cycle; only the NSE feed has a task.
4. H26-H31 are not in the owner's registry document.
5. The 2027 holidays come from two reports citing the exchange circulars. NSE's PDF timed out and was not read.
6. About 2,900 news items are stored under 24 Nov and 25 Dec 2026, both holidays. Smaller audit points are in `audit/`.

Reproduce from `audit/`, `c1/`, `h30/`, `h31/`, `year/`. Large caches are git-ignored and can be rebuilt.
