"""Market relationship graph (NetworkX, in memory) with dated snapshots in graph_nodes / graph_edges
and a GraphML export per snapshot (storage/graphs/). graph-v1.

Edges carry `basis`: observed (measured from data: correlations, co-occurring events), structural
(published facts: index membership, ETF underlying, NSE industry), or hypothesised (config/graph.yaml
transmission channels, not measured). Observed statistics carry their window and sample size.

Findings (graph_findings), using the 20 sector/thematic indices and the index-vs-Nifty pairs:
* strong:        250-session correlation >= 0.80
* changing:      60-session correlation moved >= 0.25 over the last 20 sessions, or sits in the top or
                 bottom 5% of its own 3-year range (corr_latest)
* breakdown:     60-session correlation is >= 0.30 below the 250-session correlation
* cluster:       communities of the sector graph (edges with 250-session corr >= 0.5; greedy modularity),
                 compared with the previous snapshot's communities
* cross_sector:  60-session corr >= 0.70 between sectors in different communities
* investigate:   a breakdown or changing pair whose index also had a same-session event in the last 5 sessions"""
from __future__ import annotations

import json
from datetime import date

import duckdb
import networkx as nx
import numpy as np

from imrl.config import load_yaml
from imrl.events.extract import EXTRACTOR_VERSION
from imrl.market.common import instrument_for_symbol, series, sessions

METHOD_VERSION = "graph-v1"
STRONG, MOVE, BREAK, CLUSTER_MIN, CROSS = 0.80, 0.25, 0.30, 0.50, 0.70


def _corr(a: dict, b: dict, days: list[date]) -> tuple[float | None, int]:
    common = [d for d in days if d in a and d in b]
    if len(common) < 0.9 * len(days) or len(common) < 20:
        return None, len(common)
    x, y = np.array([a[d] for d in common]), np.array([b[d] for d in common])
    if x.std() == 0 or y.std() == 0:
        return None, len(common)
    return float(np.corrcoef(x, y)[0, 1]), len(common)


def build(settings, con: duckdb.DuckDBPyConnection, rules) -> dict:
    cal = sessions(con)
    snap = cal[-1]
    g = nx.MultiDiGraph()
    inst = {i: (n, a, c) for i, n, a, c in con.execute(
        """SELECT instrument_id, name, asset_class, category FROM instruments WHERE asset_class IN
           ('equity_index','bond_index','volatility_index','money_market_index')""").fetchall()}
    for i, (n, a, c) in inst.items():
        typ = {"equity_index": "sector" if c in ("sector", "thematic") else "index", "bond_index": "bond",
               "volatility_index": "index", "money_market_index": "bond"}.get(a, a)
        g.add_node(i, node_type=typ, label=n, category=c)
    gcfg = load_yaml(settings.config_dir / "graph.yaml")
    for k, lab in gcfg["macro_labels"].items():
        g.add_node(k, node_type=k.split(":")[0], label=lab)
    etf = load_yaml(settings.config_dir / "etf_benchmarks.yaml")
    for e in etf["etfs"]:
        iid = instrument_for_symbol(con, e["symbol"])
        if iid:
            g.add_node(iid, node_type="etf", label=e["symbol"])
            g.add_edge(iid, e["benchmark"], relation="underlying", basis="structural", weight=1.0)
    gold = instrument_for_symbol(con, "GOLDBEES")
    if gold:
        g.add_node(gold, node_type="etf", label="GOLDBEES")
        g.add_edge(gold, "commodity:gold", relation="underlying", basis="structural", weight=1.0)
    # stocks: Nifty 500 membership and NSE industry -> sector exposure
    for idx, sym, isin, name, industry in con.execute("""
            WITH last AS (SELECT index_id, max(snapshot_utc) t FROM index_constituents GROUP BY 1)
            SELECT c.index_id, c.symbol, c.isin, c.company_name, c.industry FROM index_constituents c
            JOIN last ON last.index_id = c.index_id AND last.t = c.snapshot_utc""").fetchall():
        node = f"stock:{sym}"
        g.add_node(node, node_type="stock", label=name, industry=industry, isin=isin)
        g.add_edge(node, idx, relation="index_membership", basis="structural", weight=1.0)
        sec = rules.industry_to_sector.get(industry)
        if sec and idx == "NSE_IDX:NIFTY_500":
            g.add_edge(node, sec, relation="sector_exposure", basis="structural", weight=1.0,
                       attrs=json.dumps({"industry": industry}))
    for t in gcfg["transmission"]:
        g.add_edge(t["src"], t["dst"], relation="transmission", basis="hypothesised", weight=None,
                   attrs=json.dumps({"sign": t["sign"], "rationale": t["rationale"]}))
    # observed: correlations
    for a, b, w, asof, c, nv, pr, ext in con.execute("""SELECT a, b, "window", as_of, corr, n_values, pct_rank_3y, extreme
                                                         FROM corr_latest""").fetchall():
        g.add_edge(a, b, relation="correlation", basis="observed", weight=c, window=w, n=w,
                   attrs=json.dumps({"as_of": str(asof), "pct_rank_3y": pr, "extreme": ext, "history_values": nv}))
    sectors = [i for i, (n, a, c) in inst.items() if a == "equity_index" and c in ("sector", "thematic")
               and i != "NSE_IDX:NIFTY_IPO"]
    rets = {i: series(con, i) for i in sectors}
    d250, d60, d60_prev = cal[-250:], cal[-60:], cal[-80:-20]
    pair = {}
    for k, a in enumerate(sectors):
        for b in sectors[k + 1:]:
            c250, n250 = _corr(rets[a], rets[b], d250)
            c60, n60 = _corr(rets[a], rets[b], d60)
            c60p, _ = _corr(rets[a], rets[b], d60_prev)
            pair[(a, b)] = (c250, n250, c60, n60, c60p)
            if c250 is not None:
                g.add_edge(a, b, relation="correlation", basis="observed", weight=c250, window=250, n=n250,
                           attrs=json.dumps({"corr_60": c60, "n_60": n60, "corr_60_20_sessions_ago": c60p}))
    # observed: event associations (last 5 sessions, non-routine)
    recent = cal[-5:]
    for item_id, etype, eid, cat, dirn, title in con.execute(f"""
            SELECT e.item_id, x.entity_type, x.entity_id, e.category, e.direction, n.title
            FROM events e JOIN event_entities x USING (item_id, extractor_version) JOIN news_items n USING (item_id)
            WHERE e.session_date >= ? AND coalesce(e.sentiment_model, '') NOT LIKE 'skipped%'
              AND e.extractor_version = ?""", [recent[0], EXTRACTOR_VERSION]).fetchall():
        target = f"stock:{eid}" if etype == "stock" else eid
        if target not in g:
            continue
        ev = f"event:{item_id}"
        g.add_node(ev, node_type="event", label=title[:120], category=cat, direction=dirn)
        g.add_edge(ev, target, relation="event_association", basis="observed", weight=None)

    findings = []
    names = {i: inst[i][0] for i in inst}
    for (a, b), (c250, n250, c60, n60, c60p) in pair.items():
        lab = f"{names[a]} ~ {names[b]}"
        if c250 is not None and c250 >= STRONG:
            findings.append(("strong", lab, f"250-session corr {c250:.2f}", c250, n250))
        if c60 is not None and c60p is not None and abs(c60 - c60p) >= MOVE:
            findings.append(("changing", lab, f"60-session corr {c60p:.2f} -> {c60:.2f} over 20 sessions", c60 - c60p, n60))
        if c60 is not None and c250 is not None and c60 <= c250 - BREAK:
            findings.append(("breakdown", lab, f"60-session corr {c60:.2f} vs 250-session {c250:.2f}", c60 - c250, n60))
    for a, b, w, c, pr, ext in con.execute("""SELECT a, b, "window", corr, pct_rank_3y, extreme FROM corr_latest
                                               WHERE extreme <> ''""").fetchall():
        findings.append(("changing", f"{names.get(a, a)} ~ {names.get(b, b)}",
                         f"{w}-session corr {c:.2f} is {ext} ({pr:.0%} percentile)", c, w))
    # clusters
    sg = nx.Graph()
    sg.add_nodes_from(sectors)
    for (a, b), (c250, *_r) in pair.items():
        if c250 is not None and c250 >= CLUSTER_MIN:
            sg.add_edge(a, b, weight=c250)
    comms = [sorted(c) for c in nx.algorithms.community.greedy_modularity_communities(sg, weight="weight")]
    comm_of = {n: k for k, c in enumerate(comms) for n in c}
    prev = con.execute("""SELECT max(snapshot_date) FROM graph_nodes WHERE snapshot_date < ?""", [snap]).fetchone()[0]
    prev_comm = {}
    if prev:
        for nid, attrs in con.execute("SELECT node_id, attrs FROM graph_nodes WHERE snapshot_date = ? AND node_type = 'sector'",
                                      [prev]).fetchall():
            a = json.loads(attrs or "{}")
            if "community" in a:
                prev_comm[nid] = a["community"]
    for k, c in enumerate(comms):
        members = ", ".join(names[x] for x in c)
        if prev_comm:
            prev_sets = {}
            for n_, cc in prev_comm.items():
                prev_sets.setdefault(cc, set()).add(n_)
            best = max((len(set(c) & s) / len(set(c) | s) for s in prev_sets.values()), default=0)
            note = "unchanged" if best == 1 else f"changed vs {prev} (best overlap {best:.0%})"
        else:
            note = "first snapshot"
        findings.append(("cluster", f"cluster {k + 1} ({len(c)} indices)", f"{members}; {note}", float(len(c)), 250))
    for (a, b), (c250, n250, c60, n60, c60p) in pair.items():
        if c60 is not None and c60 >= CROSS and comm_of.get(a) != comm_of.get(b):
            findings.append(("cross_sector", f"{names[a]} ~ {names[b]}",
                             f"60-session corr {c60:.2f} across clusters {comm_of.get(a, -1) + 1} and {comm_of.get(b, -1) + 1}",
                             c60, n60))
    moved = {i for (i,) in con.execute("SELECT DISTINCT instrument_id FROM event_market_links WHERE session_date >= ?",
                                       [recent[0]]).fetchall()} if _has(con, "event_market_links") else set()
    for kind, subj, det, m, n in list(findings):
        if kind in ("breakdown", "changing"):
            hit = [i for i in moved if names.get(i) and names[i] in subj]
            if hit:
                findings.append(("investigate", subj, f"{kind}: {det}; same-session events in the last 5 sessions", m, n))

    for n_ in sectors:
        g.nodes[n_]["community"] = comm_of.get(n_)
    con.execute("BEGIN")
    try:
        for t in ("graph_nodes", "graph_edges", "graph_findings"):
            con.execute(f"DELETE FROM {t} WHERE snapshot_date = ?", [snap])
        con.executemany("INSERT INTO graph_nodes VALUES (?,?,?,?,?,?)",
                        [[snap, n_, d.get("node_type", "other"), str(d.get("label", n_)),
                          json.dumps({k: v for k, v in d.items() if k not in ("node_type", "label")}, default=str),
                          METHOD_VERSION] for n_, d in g.nodes(data=True)])
        con.executemany("INSERT INTO graph_edges VALUES (?,?,?,?,?,?,?,?,?,?)",
                        [[snap, u, v, d["relation"], d["basis"], d.get("weight"), d.get("window"), d.get("n"),
                          d.get("attrs"), METHOD_VERSION] for u, v, d in g.edges(data=True)])
        con.executemany("INSERT INTO graph_findings VALUES (?,?,?,?,?,?,?)",
                        [[snap, k, s, det, m, n, METHOD_VERSION] for k, s, det, m, n in findings])
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    out = settings.root / "storage" / "graphs" / f"graph_{snap}.graphml"
    out.parent.mkdir(parents=True, exist_ok=True)
    gx = nx.DiGraph()
    for n_, d in g.nodes(data=True):
        gx.add_node(n_, **{k: ("" if v is None else str(v) if not isinstance(v, (int, float)) else v) for k, v in d.items()})
    for u, v, d in g.edges(data=True):
        key = (u, v)
        if not gx.has_edge(*key) or d["relation"] == "correlation":
            gx.add_edge(u, v, **{k: ("" if x is None else x if isinstance(x, (int, float)) else str(x)) for k, x in d.items()})
    nx.write_graphml(gx, out)
    kinds = {}
    for k, *_ in findings:
        kinds[k] = kinds.get(k, 0) + 1
    return {"snapshot": str(snap), "nodes": g.number_of_nodes(), "edges": g.number_of_edges(), "findings": kinds,
            "graphml": str(out)}


def _has(con, table: str) -> bool:
    return bool(con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [table]).fetchone()[0])
