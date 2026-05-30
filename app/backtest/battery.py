"""
Realistic battery dispatch simulator with SOC, efficiency, cycle limits,
degradation costs, and transaction costs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class BatteryParams:
    power_mw: float = 10.0
    energy_mwh: float = 40.0
    duration_hours: float = 4.0
    round_trip_efficiency: float = 0.86
    min_soc: float = 0.10
    max_soc: float = 0.90
    initial_soc: float = 0.50
    max_cycles_per_day: float = 1.5
    degradation_cost_per_mwh: float = 5.00
    transaction_cost_per_mwh: float = 1.00
    dispatch_interval_minutes: int = 5

    @property
    def charge_efficiency(self) -> float:
        return self.round_trip_efficiency ** 0.5

    @property
    def discharge_efficiency(self) -> float:
        return self.round_trip_efficiency ** 0.5

    @property
    def interval_hours(self) -> float:
        return self.dispatch_interval_minutes / 60.0

    @property
    def max_charge_mwh_per_interval(self) -> float:
        return self.power_mw * self.interval_hours

    @property
    def max_discharge_mwh_per_interval(self) -> float:
        return self.power_mw * self.interval_hours


@dataclass
class BatteryState:
    soc: float = 0.50
    total_mwh_cycled: float = 0.0
    daily_mwh_cycled: float = 0.0
    last_day: int = -1


@dataclass
class DispatchResult:
    timestamp_idx: int
    action: str  # "charge", "discharge", "idle"
    mw: float
    mwh: float
    soc_before: float
    soc_after: float
    revenue: float
    degradation_cost: float
    transaction_cost: float
    net_pnl: float
    rt_lmp: float
    regime: int
    reason: str = ""


class BatterySimulator:
    def __init__(self, params: Optional[BatteryParams] = None):
        self.params = params or BatteryParams()
        self.state = BatteryState(soc=self.params.initial_soc)
        self.results: List[DispatchResult] = []

    def reset(self) -> None:
        self.state = BatteryState(soc=self.params.initial_soc)
        self.results = []

    def _can_charge(self, mwh: float, day_of_year: int) -> bool:
        p = self.params
        s = self.state
        if day_of_year != s.last_day:
            s.daily_mwh_cycled = 0.0
            s.last_day = day_of_year
        available_soc = p.max_soc - s.soc
        available_mwh = available_soc * p.energy_mwh
        cycle_budget = (p.max_cycles_per_day * p.energy_mwh) - s.daily_mwh_cycled
        return min(mwh, available_mwh, cycle_budget) > 1e-6

    def _can_discharge(self, mwh: float, day_of_year: int) -> bool:
        p = self.params
        s = self.state
        if day_of_year != s.last_day:
            s.daily_mwh_cycled = 0.0
            s.last_day = day_of_year
        available_soc = s.soc - p.min_soc
        available_mwh = available_soc * p.energy_mwh
        cycle_budget = (p.max_cycles_per_day * p.energy_mwh) - s.daily_mwh_cycled
        return min(mwh, available_mwh, cycle_budget) > 1e-6

    def charge(
        self,
        idx: int,
        rt_lmp: float,
        day_of_year: int,
        regime: int = 0,
        size_fraction: float = 1.0,
        reason: str = "",
    ) -> DispatchResult:
        p = self.params
        s = self.state

        desired_mwh = p.max_charge_mwh_per_interval * size_fraction
        available_soc = p.max_soc - s.soc
        available_mwh = available_soc * p.energy_mwh
        cycle_budget = max(0, (p.max_cycles_per_day * p.energy_mwh) - s.daily_mwh_cycled)
        actual_mwh = min(desired_mwh, available_mwh, cycle_budget)

        if actual_mwh < 1e-6:
            return self._idle(idx, rt_lmp, regime, "charge_blocked")

        energy_stored = actual_mwh * p.charge_efficiency
        soc_before = s.soc
        s.soc = min(s.soc + energy_stored / p.energy_mwh, p.max_soc)
        s.total_mwh_cycled += actual_mwh
        s.daily_mwh_cycled += actual_mwh

        cost = -rt_lmp * actual_mwh
        deg_cost = p.degradation_cost_per_mwh * actual_mwh
        tx_cost = p.transaction_cost_per_mwh * actual_mwh
        net = cost - deg_cost - tx_cost

        result = DispatchResult(
            timestamp_idx=idx,
            action="charge",
            mw=actual_mwh / p.interval_hours,
            mwh=actual_mwh,
            soc_before=soc_before,
            soc_after=s.soc,
            revenue=cost,
            degradation_cost=deg_cost,
            transaction_cost=tx_cost,
            net_pnl=net,
            rt_lmp=rt_lmp,
            regime=regime,
            reason=reason,
        )
        self.results.append(result)
        return result

    def discharge(
        self,
        idx: int,
        rt_lmp: float,
        day_of_year: int,
        regime: int = 0,
        size_fraction: float = 1.0,
        reason: str = "",
    ) -> DispatchResult:
        p = self.params
        s = self.state

        desired_mwh = p.max_discharge_mwh_per_interval * size_fraction
        available_soc = s.soc - p.min_soc
        available_mwh = available_soc * p.energy_mwh
        cycle_budget = max(0, (p.max_cycles_per_day * p.energy_mwh) - s.daily_mwh_cycled)
        actual_mwh = min(desired_mwh, available_mwh, cycle_budget)

        if actual_mwh < 1e-6:
            return self._idle(idx, rt_lmp, regime, "discharge_blocked")

        energy_delivered = actual_mwh * p.discharge_efficiency
        soc_before = s.soc
        s.soc = max(s.soc - actual_mwh / p.energy_mwh, p.min_soc)
        s.total_mwh_cycled += actual_mwh
        s.daily_mwh_cycled += actual_mwh

        revenue = rt_lmp * energy_delivered
        deg_cost = p.degradation_cost_per_mwh * actual_mwh
        tx_cost = p.transaction_cost_per_mwh * actual_mwh
        net = revenue - deg_cost - tx_cost

        result = DispatchResult(
            timestamp_idx=idx,
            action="discharge",
            mw=actual_mwh / p.interval_hours,
            mwh=actual_mwh,
            soc_before=soc_before,
            soc_after=s.soc,
            revenue=revenue,
            degradation_cost=deg_cost,
            transaction_cost=tx_cost,
            net_pnl=net,
            rt_lmp=rt_lmp,
            regime=regime,
            reason=reason,
        )
        self.results.append(result)
        return result

    def _idle(self, idx: int, rt_lmp: float, regime: int, reason: str) -> DispatchResult:
        result = DispatchResult(
            timestamp_idx=idx,
            action="idle",
            mw=0.0,
            mwh=0.0,
            soc_before=self.state.soc,
            soc_after=self.state.soc,
            revenue=0.0,
            degradation_cost=0.0,
            transaction_cost=0.0,
            net_pnl=0.0,
            rt_lmp=rt_lmp,
            regime=regime,
            reason=reason,
        )
        self.results.append(result)
        return result

    def results_to_df(self) -> "pl.DataFrame":
        import polars as pl

        if not self.results:
            return pl.DataFrame()

        return pl.DataFrame({
            "timestamp_idx": [r.timestamp_idx for r in self.results],
            "action": [r.action for r in self.results],
            "mw": [r.mw for r in self.results],
            "mwh": [r.mwh for r in self.results],
            "soc_before": [r.soc_before for r in self.results],
            "soc_after": [r.soc_after for r in self.results],
            "revenue": [r.revenue for r in self.results],
            "degradation_cost": [r.degradation_cost for r in self.results],
            "transaction_cost": [r.transaction_cost for r in self.results],
            "net_pnl": [r.net_pnl for r in self.results],
            "rt_lmp": [r.rt_lmp for r in self.results],
            "regime": [r.regime for r in self.results],
            "reason": [r.reason for r in self.results],
        })
