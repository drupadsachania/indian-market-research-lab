"""Static, offline HTML dashboard: storage/reports/dashboard.html.

Three tabs. Data: OBSERVED data only (levels, session-to-session changes, coverage, data health).
Indicators and Research (imrl.console): statistics computed in Python from the stored tables, each
with its method, window and sample size stated, plus Phase 4 pattern verdicts and Phase 5 events.
plotly.js is embedded, so the file works with no internet and no server. Regenerate with
`imrl dashboard` whenever data changes."""
from __future__ import annotations

import html
import json
from datetime import datetime

import duckdb

from imrl import console
from imrl.config import Settings
from imrl.coverage import coverage

GROUPS = {"broad": "Broad market", "equal_weight": "Broad market", "sector": "Sectors", "thematic": "Thematic",
          "gsec": "Bonds & rates", "overnight": "Bonds & rates", "volatility": "Volatility"}
GROUP_ORDER = ["Broad market", "Sectors", "Thematic", "Bonds & rates", "Volatility"]


def _label(instrument_id: str, name: str) -> str:
    return name if name and name != instrument_id else instrument_id.split(":", 1)[-1]


def collect(con: duckdb.DuckDBPyConnection) -> dict:
    inst = con.execute("""SELECT instrument_id, name, category FROM instruments
                          WHERE active AND source_id = 'nse_index_close' ORDER BY instrument_id""").fetchall()
    dates = [r[0].isoformat() for r in con.execute(
        "SELECT DISTINCT obs_date FROM price_bars WHERE source_id='nse_index_close' ORDER BY 1").fetchall()]
    pos = {d: i for i, d in enumerate(dates)}
    series = {}
    for iid, name, cat in inst:
        closes = [None] * len(dates)
        for d, c in con.execute("SELECT obs_date, close FROM price_bars WHERE instrument_id=? AND "
                                "source_id='nse_index_close' ORDER BY obs_date", [iid]).fetchall():
            closes[pos[d.isoformat()]] = c
        series[iid] = {"name": _label(iid, name), "group": GROUPS.get(cat, "Other"), "closes": closes}
    # bars per instrument per month, for the coverage heatmap
    months = [r[0] for r in con.execute(
        "SELECT DISTINCT strftime(obs_date, '%Y-%m') FROM price_bars ORDER BY 1").fetchall()]
    mpos = {m: i for i, m in enumerate(months)}
    heat = {iid: [0] * len(months) for iid, _, _ in inst}
    for iid, m, n in con.execute("""SELECT instrument_id, strftime(obs_date, '%Y-%m'), count(*)
                                    FROM price_bars GROUP BY ALL""").fetchall():
        if iid in heat:
            heat[iid][mpos[m]] = n
    sessions_per_month = [0] * len(months)
    for d in dates:
        sessions_per_month[mpos[d[:7]]] += 1
    return {"dates": dates, "series": series, "groups": GROUP_ORDER,
            "heat": {"months": months, "sessions": sessions_per_month,
                     "rows": [{"name": series[i]["name"], "counts": heat[i]} for i in heat]}}


def _snapshot_rows(con) -> list[tuple]:
    # change vs the PREVIOUS SESSION only (never across a gap in the instrument's history)
    return con.execute("""
        WITH sess AS (SELECT obs_date, lag(obs_date) OVER (ORDER BY obs_date) AS prev
                      FROM (SELECT DISTINCT obs_date FROM price_bars WHERE source_id='nse_index_close')),
             last AS (SELECT max(obs_date) AS d FROM price_bars WHERE source_id='nse_index_close')
        SELECT i.instrument_id, i.name, i.category, p.obs_date, p.close,
               CASE WHEN q.close > 0 THEN 100 * (p.close / q.close - 1) END AS chg,
               (SELECT max(close) FROM price_bars x WHERE x.instrument_id = i.instrument_id) AS hi,
               (SELECT min(close) FROM price_bars x WHERE x.instrument_id = i.instrument_id) AS lo,
               p.quality_status
        FROM instruments i
        JOIN price_bars p ON p.instrument_id = i.instrument_id
             AND p.obs_date = (SELECT max(obs_date) FROM price_bars y WHERE y.instrument_id = i.instrument_id)
        LEFT JOIN sess s ON s.obs_date = p.obs_date
        LEFT JOIN price_bars q ON q.instrument_id = i.instrument_id AND q.obs_date = s.prev
        WHERE i.source_id = 'nse_index_close'
        ORDER BY i.category, i.instrument_id""").fetchall()


def _fmt(x, nd=2):
    return "–" if x is None else f"{x:,.{nd}f}"


def _table(headers, rows, classes=None) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = []
    for k, r in enumerate(rows):
        cls = f' class="{classes[k]}"' if classes and classes[k] else ""
        body.append(f"<tr{cls}>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
    return f'<div class="tbl"><table><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def build(settings: Settings, con: duckdb.DuckDBPyConnection) -> str:
    from plotly.offline import get_plotlyjs

    data = collect(con)
    n_bars = con.execute("SELECT count(*) FROM price_bars").fetchone()[0]
    n_raw, raw_bytes = con.execute("SELECT count(*), coalesce(sum(size_bytes),0) FROM raw_files").fetchone()
    last_fetch = con.execute("SELECT max(retrieved_at_utc) FROM fetch_events").fetchone()[0]
    n_inst = con.execute("SELECT count(*) FROM instruments").fetchone()[0]
    has_fo = con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name='fo_bars'").fetchone()[0]
    n_fo = con.execute("SELECT count(*) FROM fo_bars").fetchone()[0] if has_fo else 0
    first, last = (data["dates"][0], data["dates"][-1]) if data["dates"] else ("–", "–")
    generated = datetime.now(settings.tz).strftime("%Y-%m-%d %H:%M IST")

    snap = _snapshot_rows(con)
    snap_rows, snap_cls = [], []
    for iid, name, cat, d, close, chg, hi, lo, q in snap:
        sign = "" if chg is None else ("up" if chg > 0 else "down" if chg < 0 else "")
        snap_rows.append([html.escape(_label(iid, name)), GROUPS.get(cat, cat or ""), str(d), _fmt(close),
                          f'<span class="{sign}">{"–" if chg is None else f"{chg:+.2f}%"}</span>',
                          _fmt(hi), _fmt(lo), "⚑ flagged" if q == "flagged" else ""])
        snap_cls.append("")
    cov = coverage(con)
    cov_rows = [[html.escape(r["instrument_id"].split(":", 1)[-1]), str(r["first"] or "–"), str(r["last"] or "–"),
                 f'{r["bars"]:,}', "–" if r["years"] is None else f'{r["years"]:.2f}',
                 f'<b>{r["gaps"]}</b>' if r["gaps"] else "0", r["flagged"] or ""] for r in cov]
    fetch_rows = con.execute("""SELECT source_id, outcome, count(*), min(target_date), max(target_date)
                                FROM fetch_events GROUP BY ALL ORDER BY 1, 2""").fetchall()
    src_rows = con.execute("SELECT source_id, status, name, limitations FROM sources ORDER BY status, source_id").fetchall()
    issues = con.execute("""SELECT check_name, severity, record_key, detail FROM quality_issues
                            WHERE run_id = (SELECT run_id FROM job_runs WHERE job_name='validate' AND status='succeeded'
                                            ORDER BY started_at_utc DESC LIMIT 1)
                            ORDER BY severity, check_name, record_key LIMIT 200""").fetchall()

    cards = [("Sessions", f"{len(data['dates']):,}"), ("Date range", f"{first} → {last}"),
             ("Price bars", f"{n_bars:,}"), ("Raw files", f"{n_raw:,} · {raw_bytes / 2**20:,.0f} MB"),
             ("Last fetch (UTC)", str(last_fetch or "–")),
             ("Instruments (all / in explorer)", f"{n_inst:,} / {len(data['series'])}"),
             ("F&O contract-days", f"{n_fo:,}")]
    cards_html = "".join(f'<div class="card"><div class="k">{k}</div><div class="v">{html.escape(v)}</div></div>'
                         for k, v in cards)
    # every "<" escaped as < (valid JSON): embedded text can never open or close a tag in the <script>
    payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    research = json.dumps(console.collect(con, data["dates"], data["series"]), separators=(",", ":"),
                          allow_nan=False).replace("<", "\\u003c")

    return TEMPLATE.format(
        generated=generated, cards=cards_html, plotlyjs=get_plotlyjs(), payload=payload,
        console_html=console.CONSOLE_HTML, console_js=console.CONSOLE_JS.replace("__R__", research),
        snapshot=_table(["Instrument", "Group", "Last date", "Close", "vs prev. session", "Period high",
                         "Period low", "Quality"], snap_rows, snap_cls),
        coverage=_table(["Instrument", "First", "Last", "Bars", "Years", "Gaps", "Flagged"], cov_rows),
        fetches=_table(["Source", "Outcome", "Count", "First date", "Last date"],
                       [[html.escape(a), html.escape(b), f"{c:,}", str(d), str(e)] for a, b, c, d, e in fetch_rows]),
        sources=_table(["Source", "Status", "Name", "Limitations"],
                       [[html.escape(a), f'<span class="st {html.escape(b)}">{html.escape(b)}</span>',
                         html.escape(c), html.escape(d or "")] for a, b, c, d in src_rows]),
        issues=_table(["Check", "Severity", "Record", "Detail"],
                      [[html.escape(a), html.escape(b), html.escape(c or ""), html.escape(d or "")] for a, b, c, d in issues])
        if issues else "<p class='muted'>No open issues from the latest validation run.</p>",
        n_issues=len(issues))


def write(settings: Settings, con: duckdb.DuckDBPyConnection) -> str:
    out = settings.reports_dir / "dashboard.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build(settings, con), encoding="utf-8")
    return str(out)


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>IMRL Dashboard</title>
<style>
:root {{ --bg:#f7f7f5; --panel:#ffffff; --ink:#1d1d1b; --muted:#6b6b66; --line:#e3e2dc; --accent:#2f5d8a;
        --up:#1f7a4d; --down:#b4372b; --chip:#efeee8; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#141413; --panel:#1d1d1b; --ink:#ecebe6; --muted:#a3a29b;
        --line:#33332f; --accent:#7fb0e0; --up:#5cc68f; --down:#ef7b6e; --chip:#2a2a27; }} }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; }}
header {{ padding:20px 24px 8px; }} h1 {{ margin:0; font-size:20px; }} h2 {{ font-size:16px; margin:0 0 10px; }}
.sub {{ color:var(--muted); font-size:13px; margin-top:4px; }}
main {{ padding:8px 24px 32px; display:grid; gap:16px; max-width:1500px; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:10px; }}
.card, section {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; }}
.card {{ padding:10px 12px; }} .card .k {{ color:var(--muted); font-size:12px; }} .card .v {{ font-weight:600; margin-top:2px; }}
section {{ padding:16px; min-width:0; }}
.controls {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:8px; }}
.seg {{ display:inline-flex; border:1px solid var(--line); border-radius:8px; overflow:hidden; }}
.seg button {{ border:0; background:transparent; color:var(--ink); padding:6px 10px; cursor:pointer; font:inherit; }}
.seg button.on {{ background:var(--accent); color:#fff; }}
#chart {{ height:520px; }} #heat {{ height:640px; }}
.tbl {{ overflow:auto; max-height:520px; }}
table {{ border-collapse:collapse; width:100%; font-size:13px; }}
th, td {{ text-align:left; padding:6px 8px; border-bottom:1px solid var(--line); white-space:nowrap; }}
th {{ position:sticky; top:0; background:var(--panel); color:var(--muted); font-weight:600; }}
td:nth-child(n+4) {{ font-variant-numeric:tabular-nums; }}
.up {{ color:var(--up); }} .down {{ color:var(--down); }} .muted {{ color:var(--muted); }}
.st {{ padding:1px 8px; border-radius:99px; background:var(--chip); font-size:12px; }}
.st.automatable {{ color:var(--up); }} .st.blocked {{ color:var(--down); }}
.two {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; min-width:0; }}
.two > * {{ min-width:0; }}
#tabs {{ margin:12px 24px 0; }} #tabs button {{ padding:8px 16px; font-weight:600; }}
.tab {{ display:grid; gap:16px; min-width:0; }} .tab[hidden] {{ display:none; }}
label {{ color:var(--muted); font-size:13px; display:inline-flex; gap:6px; align-items:center; }}
select, input[type=date] {{ font:inherit; color:var(--ink); background:var(--panel); border:1px solid var(--line);
  border-radius:8px; padding:5px 8px; max-width:340px; }}
a {{ color:var(--accent); }}
@media (max-width:900px) {{ .two {{ grid-template-columns:1fr; }} main, header {{ padding-left:16px; padding-right:16px; }} }}
footer {{ color:var(--muted); font-size:12px; padding:0 24px 24px; }}
</style>
<script>{plotlyjs}</script>
</head><body>
<header><h1>Indian Market Research Lab · data dashboard</h1>
<div class="sub">Generated {generated}. Data tab: observed data only. Indicators and Research: statistics computed from
stored data, each with its method and window stated. Nothing here is a recommendation. NSE price indices (not total return).
Regenerate with <code>uv run imrl dashboard</code>.</div></header>
<div class="seg" id="tabs"><button data-t="tab-data" class="on">Data</button><button data-t="tab-ind">Indicators</button>
<button data-t="tab-res">Research</button></div>
<main>
<div id="tab-data" class="tab">
<div class="cards">{cards}</div>

<section><h2>Market explorer</h2>
<div class="controls">
  <div class="seg" id="groups"></div>
  <div class="seg" id="mode"><button data-m="rebased" class="on">Rebased to 100</button><button data-m="level">Level</button></div>
  <div class="seg" id="ranges"></div>
</div>
<div id="chart"></div>
<div class="sub">Rebased: every series = 100 at the first session of the visible window. Drag on the chart to
zoom (it rebases to the new window); double-click to reset. Click legend entries to hide or show series.</div>
</section>

<section><h2>Latest snapshot</h2>{snapshot}
<div class="sub">"vs prev. session" compares with the immediately preceding NSE session only. Period high/low
cover the stored history.</div></section>

<section><h2>Coverage: bars per month</h2><div id="heat"></div>
<div class="sub">Each cell = number of daily bars stored for that instrument in that month. The top row is the
number of NSE sessions. A cell below it means missing days.</div></section>

<div class="two">
<section><h2>Coverage by instrument</h2>{coverage}</section>
<section><h2>Fetch outcomes</h2>{fetches}</section>
</div>
<div class="two">
<section><h2>Open quality flags ({n_issues})</h2>{issues}</section>
<section><h2>Source registry</h2>{sources}</section>
</div>
</div>
{console_html}
</main>
<footer>Sources: NSE (nsearchives.nseindia.com). Validation and provenance rules: docs/methodology.md.</footer>
<script>
const D = {payload};
const dark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
const C = dark ? {{bg:'#1d1d1b', ink:'#ecebe6', grid:'#33332f'}} : {{bg:'#ffffff', ink:'#1d1d1b', grid:'#ecebe6'}};
const S = {{group: D.groups[0], mode: 'rebased', range: null, button: 'All'}};
const last = D.dates.length ? D.dates[D.dates.length - 1] : null;
function shift(iso, months) {{ const d = new Date(iso + 'T00:00:00Z'); d.setUTCMonth(d.getUTCMonth() - months); return d.toISOString().slice(0, 10); }}
const RANGES = {{'1M': () => [shift(last, 1), last], '3M': () => [shift(last, 3), last], '6M': () => [shift(last, 6), last],
  'YTD': () => [last.slice(0, 4) + '-01-01', last], '1Y': () => [shift(last, 12), last], '3Y': () => [shift(last, 36), last],
  'All': () => [D.dates[0], last]}};
function seg(id, items, key, onclick) {{
  const el = document.getElementById(id); el.innerHTML = '';
  items.forEach(v => {{ const b = document.createElement('button'); b.textContent = v; b.className = (S[key] === v) ? 'on' : '';
    b.onclick = () => {{ onclick(v); [...el.children].forEach(c => c.className = c.textContent === v ? 'on' : ''); }}; el.appendChild(b); }});
}}
function render() {{
  if (!last) return;
  const [a, b] = S.range || RANGES[S.button]();
  const i0 = D.dates.findIndex(d => d >= a), i1 = D.dates.length - 1 - [...D.dates].reverse().findIndex(d => d <= b);
  const x = D.dates.slice(i0, i1 + 1);
  const traces = Object.values(D.series).filter(s => s.group === S.group).map(s => {{
    const raw = s.closes.slice(i0, i1 + 1); const base = raw.find(v => v !== null);
    const y = S.mode === 'rebased' && base ? raw.map(v => v === null ? null : 100 * v / base) : raw;
    return {{x, y, customdata: raw, name: s.name, type: 'scatter', mode: 'lines', connectgaps: false,
      hovertemplate: S.mode === 'rebased' ? '%{{y:.1f}} (close %{{customdata:,.2f}})<extra>%{{fullData.name}}</extra>'
                                           : '%{{y:,.2f}}<extra>%{{fullData.name}}</extra>'}};
  }});
  Plotly.react('chart', traces, {{paper_bgcolor: C.bg, plot_bgcolor: C.bg, font: {{color: C.ink}}, hovermode: 'x unified',
    margin: {{l: 56, r: 16, t: 10, b: 40}}, legend: {{orientation: 'h', y: -0.12}},
    xaxis: {{gridcolor: C.grid, type: 'date'}}, yaxis: {{gridcolor: C.grid, title: S.mode === 'rebased' ? 'Rebased (=100)' : 'Index level'}}}},
    {{displaylogo: false, responsive: true}});
}}
seg('groups', D.groups.filter(g => Object.values(D.series).some(s => s.group === g)), 'group', v => {{ S.group = v; render(); }});
seg('ranges', Object.keys(RANGES), 'button', v => {{ S.button = v; S.range = null; render(); }});
document.querySelectorAll('#mode button').forEach(b => b.onclick = () => {{ S.mode = b.dataset.m;
  document.querySelectorAll('#mode button').forEach(c => c.className = c === b ? 'on' : ''); render(); }});
render();
document.getElementById('chart').on('plotly_relayout', ev => {{
  if (ev['xaxis.range[0]']) {{ S.range = [ev['xaxis.range[0]'].slice(0, 10), ev['xaxis.range[1]'].slice(0, 10)]; render(); }}
  else if (ev['xaxis.autorange']) {{ S.range = null; render(); }}
}});
const H = D.heat;
Plotly.newPlot('heat', [{{type: 'heatmap', x: H.months, y: ['NSE sessions'].concat(H.rows.map(r => r.name)),
  z: [H.sessions].concat(H.rows.map(r => r.counts)), colorscale: [[0, dark ? '#2a1f1f' : '#f4e1de'], [0.5, '#9fc3e7'], [1, '#2f5d8a']],
  hovertemplate: '%{{y}} · %{{x}}: %{{z}} bars<extra></extra>', xgap: 1, ygap: 1}}],
  {{paper_bgcolor: C.bg, plot_bgcolor: C.bg, font: {{color: C.ink, size: 11}}, margin: {{l: 170, r: 10, t: 10, b: 40}},
   yaxis: {{autorange: 'reversed'}}}}, {{displaylogo: false, responsive: true}});
{console_js}
</script>
</body></html>
"""
