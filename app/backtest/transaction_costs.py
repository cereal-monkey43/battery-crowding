"""Transaction cost modeling for battery backtest."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TransactionCostModel:
    degradation_cost_per_mwh: float = 5.00
    imbalance_cost_per_mwh: float = 0.50
    scheduling_cost_per_mwh: float = 0.25
    ancillary_service_opportunity: float = 0.0

    @property
    def total_per_mwh(self) -> float:
        return (
            self.degradation_cost_per_mwh
            + self.imbalance_cost_per_mwh
            + self.scheduling_cost_per_mwh
            - self.ancillary_service_opportunity
        )

    def cost(self, mwh: float) -> float:
        return self.total_per_mwh * mwh
