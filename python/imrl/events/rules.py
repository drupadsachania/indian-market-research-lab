"""Deterministic event rules (config/events.yaml): category, routine flag and entities.
Every decision returns the evidence that produced it, so an interpretation can be audited."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from imrl.config import load_yaml

_NSE_LINK_SYMBOL = re.compile(r"/corporate/([A-Z0-9&\-]+?)_\d{6,}")
_BSE_TITLE_SCRIP = re.compile(r"\s*\(\d{5,6}\)\s*$")
_BSE_TITLE_GROUP = re.compile(r"-\$+$")
_LEGAL = re.compile(r"\b(limited|ltd\.?|pvt\.?|private|co\.?)\b", re.I)
_PUNCT = re.compile(r"[^a-z0-9& ]+")


def clean_bse_title(title: str) -> str:
    """Strip trailing BSE scrip code '(540679)' and surveillance suffix '-$'."""
    t = _BSE_TITLE_SCRIP.sub("", (title or "").strip())
    return _BSE_TITLE_GROUP.sub("", t).strip()


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", _PUNCT.sub(" ", _LEGAL.sub(" ", text.lower()))).strip()


def _kw_regex(words: list[str]) -> re.Pattern:
    alts = sorted({re.escape(w) for w in words}, key=len, reverse=True)
    return re.compile(r"(?<![A-Za-z0-9])(" + "|".join(alts) + r")(?![A-Za-z0-9])", re.I)


@dataclass
class Rules:
    reliability: dict[str, str]
    nse_subjects: list[dict]
    categories: dict[str, re.Pattern]
    sector_kw: dict[str, re.Pattern]
    macro_kw: dict[str, re.Pattern]
    names: re.Pattern | None = None              # company-name alternation (normalized text)
    name_to_symbol: dict[str, str] = field(default_factory=dict)
    nse_title_to_symbol: dict[str, tuple[str, str]] = field(default_factory=dict)   # norm(title) -> (symbol, method)
    noise: re.Pattern | None = None              # publisher auto-generated pages (routine)
    nse_phrases: list[dict] = field(default_factory=list)
    symbols: set[str] = field(default_factory=set)
    sentiment: dict = field(default_factory=dict)
    industry_to_sector: dict = field(default_factory=dict)
    bse_announcement_rules: list[dict] = field(default_factory=list)   # each with compiled "rx"
    bse_notice_rules: list[dict] = field(default_factory=list)

    @classmethod
    def load(cls, settings, con=None) -> "Rules":
        c = load_yaml(settings.config_dir / "events.yaml")
        rel = {s: k for k, ids in c["source_reliability"].items() for s in ids}
        sent_cfg = {
            **c["sentiment"],
            "macro_categories": c.get("macro_categories", []),
            "macro_tone_rules": c.get("macro_tone_rules", {}),
        }
        r = cls(rel, c["nse_subjects"], {k: _kw_regex(v) for k, v in c["categories"].items()},
                {k: _kw_regex(v) for k, v in c["sector_keywords"].items()},
                {k: _kw_regex(v) for k, v in c["macro_keywords"].items()},
                sentiment=sent_cfg, industry_to_sector=c["industry_to_sector"],
                noise=re.compile("|".join(c.get("publisher_noise", [])), re.I) if c.get("publisher_noise") else None,
                nse_phrases=c.get("nse_phrases", []),
                bse_announcement_rules=_compile_rules(c.get("bse_announcement_rules", [])),
                bse_notice_rules=_compile_rules(c.get("bse_notice_rules", [])))
        if con is not None:
            r.build_names(con, c.get("aliases", {}))
        return r

    def build_names(self, con, aliases: dict[str, list[str]]) -> None:
        """Company-name index: NSE constituent names + aliases, mapped to symbols that trade on NSE."""
        self.symbols = {s for (s,) in con.execute(
            "SELECT DISTINCT symbol FROM cm_bar_extras WHERE series IN ('EQ','BE','BZ','SM','ST')").fetchall()}
        pairs = [(n, s) for n, s in con.execute(
            "SELECT DISTINCT company_name, symbol FROM index_constituents").fetchall()]
        pairs += [(a, s) for s, names in aliases.items() for a in names]
        m = {}
        for name, sym in pairs:
            k = norm(name)
            if sym in self.symbols and k and (len(k.split()) >= 2 or len(k) >= 6 or (name, sym) in
                                              [(a, s) for s, ns in aliases.items() for a in ns]):
                m[k] = sym
        self.name_to_symbol = m
        # NSE filings: the item title is the company's registered name. Exact (normalized) title match
        # first against NSE's constituent list, then against titles whose filing link carried a valid
        # symbol (learned from the feed itself; one symbol per title, ambiguous titles dropped).
        t2s = {norm(n): (s, "nse_title_constituent") for n, s in con.execute(
            "SELECT DISTINCT company_name, symbol FROM index_constituents").fetchall() if s in self.symbols}
        learned: dict[str, set] = {}
        for title, link in con.execute("""SELECT title, link FROM news_items
                                          WHERE source_id = 'nse_announcements' AND link IS NOT NULL""").fetchall():
            mm = _NSE_LINK_SYMBOL.search(link)
            if mm and mm.group(1) in self.symbols:
                learned.setdefault(norm(title), set()).add(mm.group(1))
        for k, syms in learned.items():
            if k not in t2s and len(syms) == 1:
                t2s[k] = (next(iter(syms)), "nse_title_learned")
        self.nse_title_to_symbol = t2s
        if m:
            alts = sorted((re.escape(k) for k in m), key=len, reverse=True)
            self.names = re.compile(r"(?<![a-z0-9])(" + "|".join(alts) + r")(?![a-z0-9])")


def _compile_rules(rows: list[dict]) -> list[dict]:
    return [{**r, "rx": re.compile(r["match"], re.I)} for r in rows]


def _apply_phrases(prior, how: str, low: str, rules: Rules):
    for ph in rules.nse_phrases:
        if ph["match"] in low:
            return ph["direction"], how + f"; phrase '{ph['match']}' -> {ph['direction']}"
    return prior, how


def _bse_announcement(summary: str | None, rules: Rules) -> dict:
    """BSE free-text descriptions: BSE rules first, then NSE subject substrings on the same text."""
    text = (summary or "").strip()
    low = text.lower()
    for r in rules.bse_announcement_rules:
        m = r["rx"].search(text)
        if m:
            prior, how = _apply_phrases(r.get("prior"), f"BSE text matched '{m.group(0)[:60]}'", low, rules)
            return {"category": r["category"], "sub": r["sub"], "routine": bool(r["routine"]), "score": 3,
                    "evidence": how, "prior": prior, "official_filing": True}
    for r in rules.nse_subjects:
        if r["match"] in low:
            how = f"BSE text '{text[:80]}'" + (f" matched '{r['match']}'" if r["match"] else " (no specific rule)")
            prior, how = _apply_phrases(r.get("prior"), how, low, rules)
            return {"category": r["category"], "sub": r["sub"], "routine": bool(r["routine"]),
                    "score": 3 if r["match"] else 1, "evidence": how, "prior": prior, "official_filing": True}
    return {"category": "corporate_announcement", "sub": "other", "routine": False, "score": 1,
            "evidence": "BSE announcement (no rule matched)", "prior": None, "official_filing": True}


def nse_subject(summary: str | None) -> str:
    if summary and "|SUBJECT:" in summary:
        return summary.split("|SUBJECT:", 1)[1].strip()
    return ""


def classify(source_id: str, title: str, summary: str | None, rules: Rules) -> dict:
    """-> {category, sub, routine, score, evidence}"""
    if source_id == "nse_announcements":
        subj = nse_subject(summary)
        for r in rules.nse_subjects:
            if r["match"] in subj.lower():
                how = f"NSE subject '{subj}'" + (f" matched '{r['match']}'" if r["match"] else " (no specific rule)")
                prior, low = r.get("prior"), (summary or "").lower()
                for ph in rules.nse_phrases:
                    if ph["match"] in low:
                        prior, how = ph["direction"], how + f"; phrase '{ph['match']}' -> {ph['direction']}"
                        break
                return {"category": r["category"], "sub": r["sub"], "routine": bool(r["routine"]),
                        "score": 3 if r["match"] else 1, "evidence": how, "prior": prior, "official_filing": True}
    if source_id == "bse_announcements":
        return _bse_announcement(summary, rules)
    if source_id == "bse_notices":
        for r in rules.bse_notice_rules:
            m = r["rx"].search(title or "")
            if m:
                how = f"BSE notice title matched '{m.group(0)}'" if m.group(0) else "BSE notice (default rule)"
                return {"category": r["category"], "sub": r["sub"], "routine": bool(r["routine"]), "score": 1,
                        "evidence": how}
    if source_id == "nse_financial_results":
        return {"category": "corporate_earnings", "sub": "results", "routine": False, "score": 3,
                "evidence": "NSE financial results feed", "prior": None, "official_filing": True}
    if rules.noise is not None and rules.noise.search(title):
        return {"category": "market_commentary", "sub": "auto_generated", "routine": True, "score": 1,
                "evidence": f"publisher auto-generated page ('{rules.noise.search(title).group(0)}')"}
    if re.search(r"\b(demerg\w*|spin[- ]?off)\b", f"{title} {summary or ''}", re.I):
        return {"category": "corporate_announcement", "sub": "demerger", "routine": False, "score": 3,
                "evidence": "demerger/spin-off rule"}
    best, best_score, hits_by = "other", 0, {}
    for cat, rx in rules.categories.items():           # dict order = tie-break priority
        th = rx.findall(title)
        sh = rx.findall(summary or "")
        score = 2 * len(th) + len(sh)
        if score:
            hits_by[cat] = sorted({h.lower() for h in th + sh})
        if score > best_score:
            best, best_score = cat, score
    ev = (f"keywords for {best}: {', '.join(hits_by[best])} (score {best_score})" if best != "other"
          else "no category keywords matched")
    if source_id in ("sebi_rss", "bse_notices") and best in ("other", "market_commentary"):
        default_ev = "SEBI feed (default category)" if source_id == "sebi_rss" else "BSE notices feed (default category)"
        best, ev = "regulatory", default_ev   # bse_notices only reach here if bse_notice_rules is empty
    return {"category": best, "sub": None, "routine": False, "score": best_score, "evidence": ev}


def entities(source_id: str, title: str, summary: str | None, link: str | None, rules: Rules) -> list[tuple]:
    """-> [(entity_type, entity_id, match_text, match_method)], de-duplicated."""
    out: dict[tuple, tuple] = {}
    if source_id == "nse_announcements":
        by_title = rules.nse_title_to_symbol.get(norm(title))
        m = _NSE_LINK_SYMBOL.search(link or "")
        if by_title:
            out[("stock", by_title[0])] = ("stock", by_title[0], title, by_title[1])
        elif m and m.group(1) in rules.symbols:
            out[("stock", m.group(1))] = ("stock", m.group(1), m.group(1), "nse_link_symbol")
    if source_id == "bse_announcements":
        by_title = rules.nse_title_to_symbol.get(norm(clean_bse_title(title)))
        if by_title:
            out[("stock", by_title[0])] = ("stock", by_title[0], title, by_title[1].replace("nse_", "bse_"))
    text = f"{title} {summary or ''}"
    if source_id not in ("nse_announcements", "nse_financial_results", "bse_announcements") and rules.names is not None:
        for hit in set(rules.names.findall(norm(text))):
            sym = rules.name_to_symbol[hit]
            out.setdefault(("stock", sym), ("stock", sym, hit, "name"))
    if source_id == "nse_financial_results" and rules.names is not None:
        for hit in set(rules.names.findall(norm(title))):
            sym = rules.name_to_symbol[hit]
            out.setdefault(("stock", sym), ("stock", sym, hit, "name"))
    if source_id not in ("nse_announcements", "bse_announcements"):               # company filings: the company is the entity
        for sec, rx in rules.sector_kw.items():
            h = rx.search(text)
            if h:
                out.setdefault(("sector", sec), ("sector", sec, h.group(0), "keyword"))
        for key, rx in rules.macro_kw.items():
            h = rx.search(text)
            if h:
                et = key.split(":")[0]
                out.setdefault((et, key), (et, key, h.group(0), "keyword"))
    return list(out.values())
