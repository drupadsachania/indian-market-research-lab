"""Round-trip trading cost for a long-only delivery basket in the Indian cash market.

cost per rupee bought  = STT + stamp duty + exchange charge + SEBI fee + brokerage
                         + GST x (brokerage + exchange charge + SEBI fee) + half spread + impact
cost per rupee sold    = the same without stamp duty, with sell-side STT
impact (each side)     = coef x daily volatility x sqrt(position / median daily traded value)
                         (square-root law: Almgren et al. 2005; Toth et al. 2011)

Rebalance cost = one-way turnover x (buy cost + sell cost): every rupee replaced is sold once and
bought once. Rates live in config/alpha.yaml with the date they were checked."""
from __future__ import annotations

import numpy as np


def fees(c: dict, side: str) -> float:
    gst = c["gst_rate"] * (c["brokerage"] + c["exchange_txn"] + c["sebi_fee"])
    base = c["exchange_txn"] + c["sebi_fee"] + c["brokerage"] + gst
    if side == "buy":
        return base + c["stt_buy"] + c["stamp_buy"]
    return base + c["stt_sell"]


def impact(c: dict, daily_vol, median_turnover):
    """Per-side price impact as a fraction, per name (arrays allowed)."""
    v = np.asarray(daily_vol, float)
    adv = np.asarray(median_turnover, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return c["impact_coef"] * v * np.sqrt(c["position_inr"] / adv)


def round_trip(c: dict, daily_vol=None, median_turnover=None) -> np.ndarray | float:
    """Full round trip (buy then sell) per name, as a fraction of the position."""
    rt = fees(c, "buy") + fees(c, "sell") + 2 * c["half_spread"]
    if daily_vol is None:
        return rt
    return rt + 2 * impact(c, daily_vol, median_turnover)


def one_way_turnover(prev: set, new: set) -> float:
    """Share of an equal-weight basket replaced (drift between rebalances ignored). First basket = 1."""
    if not new:
        return 0.0
    if not prev:
        return 1.0
    return 0.5 * sum(abs((1 / len(new) if k in new else 0.0) - (1 / len(prev) if k in prev else 0.0))
                     for k in prev | new)


def describe(c: dict) -> str:
    b, s = fees(c, "buy"), fees(c, "sell")
    return (f"statutory and broker fees {b:.3%} buy + {s:.3%} sell, half spread {c['half_spread']:.2%} per side, "
            f"square-root impact at Rs {c['position_inr']:,.0f} per position (coef {c['impact_coef']})")
