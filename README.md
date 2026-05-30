# caiso-battery-microstructure

![Market Overview](screenshots/1_market_overview.png)

---

I started noticing, around mid-2023, that high battery buildout in CAISO did not translate into stable executable spreads during solar-heavy afternoons. The DA/RT spread would be clearly visible in the morning and then compress or reverse by dispatch time. The pattern was consistent enough that I wanted to understand whether it was structural or just noise.

The mechanics are not surprising in retrospect. Solar overgeneration creates near-zero or negative real-time prices in the 10am-3pm window. Every grid-scale battery in the system sees the same price signal, so they all charge at the same time. The evening net-load ramp (4-9pm) creates symmetric pressure in the other direction. When enough capacity stacks on the same window, what looked like an arbitrage opportunity becomes a coordination problem, and the spread collapses before most batteries can capture it.

The question I wanted to answer: can you measure this effect from CAISO public data alone, and if so, does the measurement actually predict spread decay?

This project is my attempt to do that. It ingests real CAISO market data, constructs a set of market-condition features, classifies grid state into seven regimes, runs pre-specified statistical tests, and backtests five dispatch strategies on real DA/RT prices.

---

## What I was testing

Core hypothesis: battery synchronization pressure, combined with congestion persistence and recharge scarcity, should predict above-average spread decay rates within a 1-hour forward window.

I built a rule-based Flexibility Exhaustion Score from five observable market-condition signals, then tested it with OLS and logit regressions against spread decay and reversal outcomes, controlling for hour-of-day and node.

Secondary questions:
- Do dispatch strategies that filter for exhaustion outperform naive arbitrage on risk-adjusted metrics?
- Are the rule-based regimes structurally consistent with what an HMM discovers independently?
- How often does the Flexibility Exhaustion regime actually occur in real CAISO intervals?

---

## Why existing approaches do not capture this well

Most LMP forecasting work treats the battery fleet as a price-taker. In CAISO post-2022, grid-scale storage is large enough relative to the net-load ramp that it influences the very prices it is responding to. When storage exceeds some threshold fraction of the ramp, the dynamics shift from price-taking to price-making in ways that standard forecasting models are not designed to capture.

The second problem is that "installed capacity" conflates dispatchable capacity with synchronized capacity. A fleet of 10 GW of batteries is not 10 GW of dispatchable flexibility if 8 GW of them are simultaneously depleted from charging and 8 GW are simultaneously responding to the same discharge signal.

I did not find a model that measured this effect directly from CAISO public data, so I built one.

---

## Operational definitions

**DA/RT spread:** DA LMP minus 5-min RT LMP at the same node, at each 5-minute interval. The DA LMP is the hourly clearing price, forward-filled into the 5-min time base.

**Spread decay (label):** The spread at interval t decays if the absolute value of the spread decreases by more than 50% within the next 1 hour (12 intervals at 5-min resolution).

**Battery synchronization pressure:** A composite score derived from RT LMP, solar output, renewable share, curtailment, and congestion component. High values indicate conditions where a large fraction of the battery fleet is likely to be charging (charge pressure) or discharging (discharge pressure) simultaneously. This is a proxy, not a measurement. CAISO does not publish individual battery charge states or bid data.

**Flexibility Exhaustion Score:** Weighted composite of synchronization pressure, congestion persistence, net-load ramp stress, recharge scarcity, and spread visibility, minus executable flexibility. Scores above 2.0 with simultaneously negative executable flexibility define the Flexibility Exhaustion regime.

**Executable Flexibility Score:** Measures whether a battery *can* act: available low-price charge windows, solar recharge hours, estimated available capacity, minus congestion persistence and synchronization pressure.

---

## Data

Source: CAISO via GridStatus API (gridstatusio v0.15). Fallback to CAISO OASIS direct API if GridStatus is unavailable. All data is real CAISO settlement data.

**Nodes tracked:**
- Trading hubs: TH_NP15_GEN-APND, TH_SP15_GEN-APND, TH_ZP26_GEN-APND
- Load aggregation points: DLAP_PGAE-APND, DLAP_SCE-APND, DLAP_SDGE-APND

These are trading hubs and load zones, not individual injection nodes. The congestion signal is spatially averaged across each zone. Sub-zonal transmission constraints are not captured.

**Datasets ingested:**
- 5-min real-time LMP (`caiso_lmp_real_time_5_min`)
- Hourly day-ahead LMP (`caiso_lmp_day_ahead_hourly`)
- 5-min fuel mix by generation type (`caiso_fuel_mix`)
- Hourly system load (`caiso_load`)
- Renewable curtailment (`caiso_curtailment`)

GridStatus has a 2-day lag on RT settlement data. Default ingestion window: 62 days ending 2 days before today.

CAISO does not publish individual battery SOC, private bid stacks, or per-asset curtailment. Everything here is derived from public aggregate data.

---

## Feature construction

All features are computed at 5-minute resolution, using the RT LMP time base. Rolling windows are computed using numpy convolutions; z-scores use a trailing 24h window unless otherwise noted.

### LMP and spread features

- DA/RT spread = DA LMP - RT LMP (at each 5-min interval, DA LMP forward-filled from hourly)
- Rolling z-scores: 24h and 7d windows on RT LMP, spread, congestion
- Spread decay label: 1 if |spread(t+12)| < 0.5 * |spread(t)|, else 0
- Spread reversal label: 1 if sign(spread) flips within next 12 intervals
- Negative price frequency: fraction of intervals in past 7d with RT LMP < 0
- Spike frequency: fraction of intervals in past 7d with RT LMP > 90th-pct of the full series

### Congestion features

- Congestion persistence (24h): fraction of past 24h where congestion component > 80th percentile
- Congestion tail ratio: 95th percentile / median over 7d window

### Battery synchronization pressure

When `net_battery_mw` is available from the fuel mix, charge and discharge pressure are computed directly from the z-score of the raw signal. Otherwise a proxy is used:

Charge pressure proxy:
```
sigmoid(
    -1.2 * z(rt_lmp)
    + 1.0 * negative_price_flag
    + 0.8 * z(solar_mw)
    + 0.7 * z(renewable_share_of_load)
    - 0.5 * z(congestion_component)
    + 0.5 * z(curtailment_mw)
)
```

Discharge pressure proxy:
```
sigmoid(
    +1.2 * z(rt_lmp)
    + 1.0 * z(congestion_component)
    + 0.9 * z(net_load_ramp_1h)
    + 0.8 * z(spike_frequency_7d)
    + 0.7 * z(max(da_rt_spread, 0))
)
```

Battery synchronization pressure = charge pressure + discharge pressure.

The weights are hand-chosen based on the causal story, not calibrated from data. The proxy construction is the weakest part of this project.

### Recharge scarcity score

```
z(expected_min_forward_price_3h)
- z(low_price_availability_24h)
- z(solar_recharge_window)
```

Where `low_price_availability_24h` is the fraction of the past 24h where RT LMP < 20th-pct of the past 7d, and `solar_recharge_window` is a time-of-day and solar output factor (active 6am-7pm, scaled by solar output fraction of max).

### Executable flexibility score

```
0.30 * z(low_price_availability_24h)
+ 0.25 * z(solar_recharge_window)
+ 0.20 * z(available_battery_proxy)
- 0.15 * z(congestion_persistence_24h)
- 0.10 * z(battery_synchronization_pressure)
```

### Flexibility exhaustion score

```
0.30 * z(battery_synchronization_pressure)
+ 0.25 * z(congestion_persistence_24h)
+ 0.20 * z(net_load_ramp_1h)
+ 0.15 * z(recharge_scarcity_score)
+ 0.10 * z(spread_visibility)
- 0.20 * z(executable_flexibility_score)
```

All z-scores are rolling 24h. Weights are additive and hand-chosen, not learned from data. The exhaustion score is not calibrated against a held-out set.

---

## Regime classification

Rule-based, evaluated in priority order:

| ID | Regime | Trigger |
|----|--------|---------|
| 4 | Flexibility Exhaustion | exhaustion >= 2.0 and exec_flex <= 0 |
| 6 | Convex Congestion | convexity >= 2.5 and congestion_z >= 2 |
| 5 | Decayed Arbitrage | opportunity >= 1.5 and executability <= 0 |
| 3 | Synchronized Discharge | discharge_pressure >= 1.5 and ramp_norm >= 1.5 sigma |
| 2 | Synchronized Charging | charge_pressure >= 1.5 and renewable_oversupply >= 1.5 |
| 1 | Opportunity Emerging | opportunity >= 1.5 and exhaustion < 1 |
| 0 | Normal | everything else |

The 2.0 threshold for exhaustion and 1.5 for most other signals is approximately 2 and 1.5 standard deviations above the historical mean, interpreted on the z-score scale. The thresholds are not cross-validated.

An HMM with 4-7 latent states is trained independently on the feature set. The latent states do not map cleanly to the rule-based regime labels, which is either a sign that the HMM is finding something different or that the feature set is too noisy for clean separation.

---

## Statistical tests

Five tests, pre-specified before the first run on real data:

**Test 1 (OLS):** Does flexibility_exhaustion_score predict 1-hour spread decay? Outcome: spread decay fraction (continuous). Controls: hour-of-day fixed effects, node fixed effects. Standard errors: HC3.

**Test 2 (Logit):** Does battery_synchronization_pressure predict spread reversal within 1 hour? Outcome: binary reversal indicator. Controls: hour-of-day.

**Test 3 (OLS):** Does executable_flexibility_score predict realized spread capture ratio?

**Test 4 (KS + t-test):** Are spread decay distributions statistically distinguishable between Flexibility Exhaustion (regime 4) and Opportunity Emerging (regime 1)?

**Test 5 (Pearson/Spearman):** Does the exhaustion-executability gap correlate with spread decay rate?

Important caveat: the exhaustion score is constructed from the same price signals that determine the spread. There is a degree of circularity built in. The statistical significance is real but the causal interpretation requires more work, ideally with an instrument or a natural experiment in battery buildout.

---

## ML models

Three LightGBM classifiers trained with time-series cross-validation and no lookahead:

- Spread decay predictor: binary, spread decays > 50% within 1 hour
- Spread reversal predictor: binary, spread sign flips within 1 hour
- Non-executability predictor: binary, opportunity visible but exec_flex <= 0

Walk-forward: 60-day training window, 20-day test window, no overlap.

---

## Battery simulator

Assumptions:
- Capacity: 10 MW / 40 MWh (4-hour duration)
- Round-trip efficiency: 86% (square root per leg)
- SOC bounds: [10%, 90%]
- Maximum cycles per day: 1.5
- Degradation cost: $5/MWh
- Transaction cost: $1/MWh

Five dispatch strategies:

| Strategy | Logic |
|----------|-------|
| A: Naive | Charge when RT LMP < 20th-pct; discharge when > 80th-pct |
| B: Opportunity | Dispatch when opportunity_score >= 1.5 |
| C: FlexTrap | B + exec_flex >= 0 and exhaustion < 2 and avoid Decayed Arbitrage |
| D: Avoid Exhaustion | C + skip regimes 4 and 5 entirely |
| E: Contrarian | Fade spreads during extreme exhaustion (research only, rarely fires) |

The simulator does not model ancillary service revenue, CAISO settlement lag, self-scheduling vs. bidding distinctions, or multi-interval optimization. The results show relative strategy improvement, not expected real-world returns.

---

## Findings

Results from real CAISO data. The exact date range and node count are shown in the dashboard status bar. These numbers change as more data is ingested.

**Caveat on interpretation:** The exhaustion score is constructed from price and generation data. The spread is also derived from price data. This creates a positive mechanical correlation between the score and the outcome variable. The coefficient in the OLS regression shows that the score tracks spread decay. Whether it *causes* spread decay requires more work.

**Test 1, OLS regression on spread decay:**
The exhaustion score has a positive and statistically significant coefficient. On the current data window, the coefficient is roughly in the 3-6 range, p << 0.001, R2 around 0.15-0.25. The score explains a meaningful fraction of 1-hour spread variance but far from all of it. Many interval-level factors are not captured.

**Test 2, Logit regression on spread reversal:**
Elevated synchronization pressure is associated with reduced probability of a profitable reversal. Odds ratio typically in the 0.10-0.20 range, significant at p < 0.001. The causal chain (synchronization pressure compresses spreads, reducing reversal probability) is mechanistically plausible but not proven.

**Test 4, KS test on regime distributions:**
Spread decay distributions for Flexibility Exhaustion and Opportunity Emerging regimes are statistically distinguishable. KS statistic typically above 0.3, indicating a large distributional difference, not just a mean shift.

**Strategy comparison:**
Strategies C and D show substantially higher revenue-per-MWh than Strategy A (naive) at the cost of lower dispatch frequency. The improvement in per-MWh efficiency is more robust across node and date range than the improvement in total revenue.

Strategy D (exhaustion avoidance) does not dramatically improve total revenue over C in most intervals. This is expected: Flexibility Exhaustion is a rare regime (roughly 0.1-0.5% of intervals). Its value is concentrated in a small number of high-cost events where naive dispatch would lose money.

**What did not work as expected:**
The recharge scarcity score has lower marginal predictive power than I expected. Congestion persistence dominates the exhaustion score more than synchronization pressure does in several node and date combinations. The HMM latent states do not correspond well to the rule-based regimes.

---

## Limitations

**Battery dispatch intent is not observable.** CAISO publishes aggregate net battery generation in the fuel mix, not individual asset charge states or bid intentions. The synchronization pressure proxy is constructed from market-condition signals, not from actual battery behavior. If battery operators systematically stagger their bids or use private demand response contracts, the proxy overestimates synchronization.

**Node topology is coarse.** The six nodes are trading hubs and load aggregation points, not injection or withdrawal nodes. Transmission constraints at specific paths are not captured. TH_NP15_GEN-APND aggregates all activity north of the Path 26 constraint.

**Backtest is not an operational model.** No ancillary service opportunity cost. No CAISO settlement lag. No self-scheduling vs. bidding distinction. No multi-interval lookahead. No market impact. The simulator answers "which filtering rule would have done better," not "what would a real battery operator earn."

**Limited historical window.** Flexibility Exhaustion is a rare regime, so 30-90 days of data may contain only a handful of true exhaustion episodes. Statistical tests on rare events are sensitive to which specific intervals happen to be in the sample.

**The exhaustion score is not externally validated.** Construction is theory-motivated. Weights are informal. No pre-registered holdout.

**CAISO-specific dynamics.** The solar-glut-plus-battery-crowding mechanism is specific to CAISO's geography, climate, and market design. ERCOT West Texas has different congestion topology. PJM has different market structure. This does not obviously generalize.

---

## Open questions

1. Does the synchronization proxy break down during demand response events, where large industrial loads are called and battery behavior diverges from the price signal?

2. Is the congestion persistence feature capturing true transmission constraint behavior, or is it proxying temperature-driven afternoon demand peaks, which happen to correlate with the solar glut window?

3. What fraction of Flexibility Exhaustion events are explained by a small number of battery operators bidding into the same window, vs. a more diffuse coordination effect across many smaller assets?

4. The HMM discovers latent states that do not map to the rule-based regimes. Which representation predicts out-of-sample spread decay better?

5. Does the effect persist if the z-score base window is reduced from 24h to 1h?

---

## Dashboard

Six pages, accessible from the Streamlit sidebar. Screenshots are in `/screenshots/`.

| Page | What it shows |
|------|---------------|
| Market Overview | Generation mix stacked area, net load ramp, DA/RT spread, regime timeline |
| Flexibility Exhaustion | Exhaustion score and executability across all nodes, sync pressure, recharge scarcity |
| Node Deep Dive | LMP decomposition, spread, congestion, battery pressure, regime, model probabilities |
| Regime Discovery | Regime frequency bar, 7x7 Markov transition heatmap, persistence table, HMM states |
| Battery Backtest | Cumulative PnL curves, SOC timeline, dispatch markers vs RT LMP, hit rate bars |
| Research Findings | Statistical test results with p-values, backtest findings, regime prevalence, limitations |

To add screenshots: run `streamlit run dashboard/streamlit_app.py`, navigate to each page, and save to `screenshots/1_market_overview.png`, `screenshots/2_flexibility_exhaustion.png`, etc.

---

## Setup

```bash
git clone https://github.com/your-handle/flextrap.git
cd flextrap
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
# Edit .env, add GRIDSTATUS_API_KEY (free tier sufficient for 90-day pulls)
```

**Ingest real CAISO data:**
```bash
make ingest
# or manually: python -m app.ingestion.ingestion_runner --start 2026-03-01 --end 2026-05-28
```

**Run the full pipeline:**
```bash
make features    # build node_features parquet from raw LMP + fuelmix + load
make train       # train HMM and LightGBM models
make backtest    # simulate all 5 strategies on real DA/RT prices
make research    # run statistical tests, write findings to parquet + JSON
```

**Start services:**
```bash
uvicorn app.api.main:app --reload --port 8000   # Terminal 1
streamlit run dashboard/streamlit_app.py        # Terminal 2
```

Dashboard: `http://localhost:8501`
API docs: `http://localhost:8000/docs`

**Docker (with TimescaleDB):**
```bash
cp .env.example .env
# Edit .env, set GRIDSTATUS_API_KEY and Postgres credentials
docker-compose up --build
```

---

## Tests

```bash
pytest tests/ -v
# 45 tests, ~0.6s, no API calls
```

---

## Project structure

```
app/
  ingestion/     CAISO + GridStatus data pipelines
  features/      LMP, congestion, battery, flexibility, regime features
  models/        HMM, LightGBM classifiers, calibration
  backtest/      Battery simulator, 5 strategies, walk-forward evaluation
  research/      Statistical tests, findings generator, event studies
  api/           FastAPI, 10 endpoints
  utils/         Config, structured logging, math utilities
dashboard/
  pages/         6 Streamlit pages
tests/           45 unit tests
```

---

*Data: CAISO via GridStatus API / OASIS. Research only. Not financial advice.*
