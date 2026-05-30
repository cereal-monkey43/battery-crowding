"""
Battery dispatch strategies A through E.
Each strategy takes a feature row and returns an action and size_fraction.
"""
from __future__ import annotations

from typing import NamedTuple


class DispatchDecision(NamedTuple):
    action: str  # "charge", "discharge", "idle"
    size_fraction: float
    reason: str


def strategy_a_naive(row: dict) -> DispatchDecision:
    """
    Strategy A: Naive arbitrage
    Charge when RT LMP < 20th percentile, discharge when > 80th percentile.
    """
    rt = row.get("rt_lmp", 0.0)
    q20 = row.get("rt_lmp_q20_7d", 0.0)
    q80 = row.get("rt_lmp_q80_7d", 50.0)

    if rt is None or q20 is None or q80 is None:
        return DispatchDecision("idle", 0.0, "missing_data")

    if rt < q20:
        return DispatchDecision("charge", 1.0, "price_below_q20")
    elif rt > q80:
        return DispatchDecision("discharge", 1.0, "price_above_q80")
    return DispatchDecision("idle", 0.0, "price_in_range")


def strategy_b_opportunity(row: dict) -> DispatchDecision:
    """
    Strategy B: Opportunity-only
    Dispatch when opportunity_score >= 1.5, ignore flexibility exhaustion.
    """
    opp = row.get("opportunity_score", 0.0) or 0.0
    spread = row.get("da_rt_spread", 0.0) or 0.0

    if opp < 1.5:
        return DispatchDecision("idle", 0.0, "low_opportunity")

    if spread < 0:
        return DispatchDecision("charge", 1.0, "opp_rt_below_da")
    elif spread > 0:
        return DispatchDecision("discharge", 1.0, "opp_rt_above_da")
    return DispatchDecision("idle", 0.0, "zero_spread")


def strategy_c_flextrap(row: dict) -> DispatchDecision:
    """
    Strategy C: FlexTrap-aware
    Dispatch only when opportunity is high AND flexibility is not exhausted.
    Reduces size in exhaustion regimes and high synchronization.
    """
    opp = row.get("opportunity_score", 0.0) or 0.0
    flex_exhaust = row.get("flexibility_exhaustion_score", 0.0) or 0.0
    exec_flex = row.get("executable_flexibility_score", 0.0) or 0.0
    regime = row.get("regime", 0) or 0
    sync_pressure = row.get("battery_synchronization_pressure", 0.0) or 0.0
    spread = row.get("da_rt_spread", 0.0) or 0.0

    if opp < 1.5:
        return DispatchDecision("idle", 0.0, "low_opportunity")
    if exec_flex < 0:
        return DispatchDecision("idle", 0.0, "low_exec_flexibility")
    if flex_exhaust >= 2.0:
        return DispatchDecision("idle", 0.0, "exhaustion_blocked")
    if regime == 5:  # Decayed Arbitrage
        return DispatchDecision("idle", 0.0, "decayed_arbitrage")

    # Size reduction
    size = 1.0
    if regime == 4:  # Flexibility Exhaustion
        size *= 0.5
    if sync_pressure >= 2.0:
        size *= 0.5

    # Size increase when very favorable
    if opp >= 2.5 and flex_exhaust < 0.5:
        size = min(size * 1.5, 1.0)

    if spread < 0:
        return DispatchDecision("charge", size, "flextrap_charge")
    elif spread > 0:
        return DispatchDecision("discharge", size, "flextrap_discharge")
    return DispatchDecision("idle", 0.0, "zero_spread")


def strategy_d_exhaustion_avoidance(row: dict) -> DispatchDecision:
    """
    Strategy D: Exhaustion-avoidance
    Same as C but completely avoids Flexibility Exhaustion, Decayed Arbitrage,
    and Synchronized Discharge with high recharge scarcity.
    """
    regime = row.get("regime", 0) or 0
    recharge_scarcity = row.get("recharge_scarcity_score", 0.0) or 0.0

    if regime == 4:
        return DispatchDecision("idle", 0.0, "avoid_exhaustion")
    if regime == 5:
        return DispatchDecision("idle", 0.0, "avoid_decayed")
    if regime == 3 and recharge_scarcity > 1.5:
        return DispatchDecision("idle", 0.0, "avoid_sync_discharge_scarce_recharge")

    return strategy_c_flextrap(row)


def strategy_e_contrarian(row: dict) -> DispatchDecision:
    """
    Strategy E: Contrarian (research only)
    Fades obvious spreads during extreme flexibility exhaustion.
    Tests if crowded trade reversal has positive EV.
    """
    flex_exhaust = row.get("flexibility_exhaustion_score", 0.0) or 0.0
    opp = row.get("opportunity_score", 0.0) or 0.0
    spread = row.get("da_rt_spread", 0.0) or 0.0

    if flex_exhaust >= 3.0 and opp >= 2.0:
        # Fade the spread: do the opposite of what opp says
        if spread > 0:
            return DispatchDecision("charge", 0.5, "contrarian_fade_high_spread")
        elif spread < 0:
            return DispatchDecision("discharge", 0.5, "contrarian_fade_negative_spread")

    return DispatchDecision("idle", 0.0, "contrarian_no_signal")


STRATEGIES = {
    "A": strategy_a_naive,
    "B": strategy_b_opportunity,
    "C": strategy_c_flextrap,
    "D": strategy_d_exhaustion_avoidance,
    "E": strategy_e_contrarian,
}
