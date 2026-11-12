# Scheduled task: IMRL news cycle and Claude event review

Create this as a Claude desktop scheduled task (Code tab, Scheduled, New task) or approve it when
Claude offers to create it. It is the "Claude as validator" step chosen on 2026-11-12, with no paid API.

* Task id: `imrl-news-review`
* Schedule: `0 9,19 * * *` (09:00 and 19:00 local). Twice a day because NSE's announcements feed only
  holds about 20 hours of items. Tasks run only while the Claude app is open; a missed run starts on
  the next launch.
* Folder: `C:\Users\Drupad\Quants Finance\indian-market-research-lab`

## Prompt

You are running the scheduled news cycle for the Indian Market Research Lab (IMRL), a private, local
research system (not a trading system). Repository: C:\Users\Drupad\Quants Finance\indian-market-research-lab.
Work only inside that folder. Do not commit to git, do not push, do not install anything, do not edit code
or config, and never modify the database except through the imrl commands below.

Step 1: collect and process news. From the repository root run:

    powershell -ExecutionPolicy Bypass -File .\scripts\daily_news.ps1

This fetches the RSS feeds (NSE announcements, SEBI, ET/Business Standard/Mint/BusinessLine markets) and
NSE constituent lists with the polite Rust fetcher, registers them, and runs `imrl news` (load, event
extraction with rules + local FinBERT, event-market links, graph snapshot, report). If a single feed fails,
note it and continue. If the whole script fails, report the error output and stop.

Step 2: review machine interpretations (you are the independent second opinion). Run:

    uv run --no-sync imrl review-export --limit 60

If it prints "nothing to review", skip to Step 3. Otherwise open the JSON file it names
(storage\reviews\pending\<batch>.json). It contains `instructions`, `allowed` values, `output_file`,
`output_format` and `items`. For EVERY item, judge the machine interpretation from the item's title and
summary ONLY:

- Do not open links, browse, or fetch article pages (publisher copyright; only headlines and summaries are stored).
- category: the single best value from allowed.category.
- direction: likely tone of the news for the named entities (positive | negative | neutral | unclear). It is
  not a price forecast. Boilerplate exchange filings whose substance is in an attachment are usually
  "unclear"; routine statements with no implication are "neutral"; order wins, buybacks and dividends are
  usually "positive"; delays, defaults and penalties are usually "negative".
- confidence: low | medium | high, how clear the text is.
- agrees: true only if you agree with BOTH the machine category and the machine direction.
- entities: null if the machine entity list is acceptable, otherwise a list of corrected ids in the same
  style (e.g. "stock:TCS", "NSE_IDX:NIFTY_BANK", "macro:inflation").
- rationale: one or two sentences citing words in the text. Never invent facts, figures or prices.

Write the result as UTF-8 JSON to exactly the path in `output_file`, shaped like `output_format`:
{"batch_id": <same batch id>, "reviewer": "claude-code scheduled task imrl-news-review (<your model name>)",
"reviews": [one object per item, every item exactly once]}. Then run:

    uv run --no-sync imrl review-import --file "<output_file>"

If it prints "review file rejected: ...", fix exactly what it names and run the import once more. Do not
retry more than once.

Step 3: summarise in a few lines: feeds fetched and any failures; new news items and events (from the
`imrl news` output); how many items you reviewed, how many you disagreed with, and the main kinds of
disagreement; and the path of the event report (storage\reports\events\events_<session>.md). Do not draw
market conclusions or make predictions.
