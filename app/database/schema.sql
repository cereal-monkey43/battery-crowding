CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;

CREATE TABLE IF NOT EXISTS lmp_prices (
    timestamp_utc   TIMESTAMPTZ NOT NULL,
    node_id         TEXT        NOT NULL,
    market          TEXT        NOT NULL,
    lmp             FLOAT,
    energy          FLOAT,
    congestion      FLOAT,
    losses          FLOAT,
    data_source     TEXT,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (timestamp_utc, node_id, market)
);

CREATE TABLE IF NOT EXISTS system_load (
    timestamp_utc       TIMESTAMPTZ PRIMARY KEY,
    actual_load_mw      FLOAT,
    forecast_load_mw    FLOAT,
    load_error_mw       FLOAT,
    net_load_mw         FLOAT,
    net_load_ramp_1h    FLOAT,
    net_load_ramp_3h    FLOAT
);

CREATE TABLE IF NOT EXISTS generation_mix (
    timestamp_utc           TIMESTAMPTZ PRIMARY KEY,
    solar_mw                FLOAT,
    wind_mw                 FLOAT,
    battery_mw              FLOAT,
    natural_gas_mw          FLOAT,
    hydro_mw                FLOAT,
    imports_mw              FLOAT,
    renewable_total_mw      FLOAT,
    renewable_share_of_load FLOAT,
    battery_charge_mw       FLOAT,
    battery_discharge_mw    FLOAT,
    net_battery_mw          FLOAT
);

CREATE TABLE IF NOT EXISTS curtailment (
    timestamp_utc           TIMESTAMPTZ PRIMARY KEY,
    solar_curtailment_mw    FLOAT,
    wind_curtailment_mw     FLOAT,
    total_curtailment_mw    FLOAT
);

CREATE TABLE IF NOT EXISTS node_features (
    timestamp_utc                   TIMESTAMPTZ NOT NULL,
    node_id                         TEXT        NOT NULL,
    rt_lmp                          FLOAT,
    da_lmp                          FLOAT,
    da_rt_spread                    FLOAT,
    abs_spread                      FLOAT,
    spread_z_24h                    FLOAT,
    spread_z_7d                     FLOAT,
    spread_visibility               FLOAT,
    spread_decay_1h                 FLOAT,
    spread_decay_3h                 FLOAT,
    spread_reversal_1h              INT,
    spread_reversal_3h              INT,
    congestion_component            FLOAT,
    congestion_z_24h                FLOAT,
    congestion_persistence_24h      FLOAT,
    congestion_tail_ratio_7d        FLOAT,
    price_volatility_24h            FLOAT,
    spike_frequency_7d              FLOAT,
    negative_price_frequency_7d     FLOAT,
    net_load_ramp_1h                FLOAT,
    renewable_oversupply_score      FLOAT,
    battery_charge_pressure         FLOAT,
    battery_discharge_pressure      FLOAT,
    battery_synchronization_pressure FLOAT,
    recharge_scarcity_score         FLOAT,
    executable_flexibility_score    FLOAT,
    flexibility_exhaustion_score    FLOAT,
    opportunity_score               FLOAT,
    executability_score             FLOAT,
    convexity_score                 FLOAT,
    regime                          INT,
    PRIMARY KEY (timestamp_utc, node_id)
);

CREATE TABLE IF NOT EXISTS model_predictions (
    timestamp_utc           TIMESTAMPTZ NOT NULL,
    node_id                 TEXT        NOT NULL,
    prob_spread_decay_1h    FLOAT,
    prob_spread_reversal_1h FLOAT,
    prob_non_executable     FLOAT,
    expected_capture_ratio  FLOAT,
    model_version           TEXT        NOT NULL,
    PRIMARY KEY (timestamp_utc, node_id, model_version)
);

CREATE TABLE IF NOT EXISTS backtest_results (
    id                      SERIAL PRIMARY KEY,
    node_id                 TEXT,
    strategy                TEXT,
    run_date                TIMESTAMPTZ DEFAULT NOW(),
    start_date              DATE,
    end_date                DATE,
    total_revenue           FLOAT,
    net_revenue             FLOAT,
    revenue_per_mwh         FLOAT,
    revenue_volatility      FLOAT,
    max_drawdown            FLOAT,
    hit_rate                FLOAT,
    avg_capture_ratio       FLOAT,
    false_positive_rate     FLOAT,
    reversal_loss           FLOAT,
    avoided_loss_exhaustion FLOAT,
    metadata                JSONB
);

CREATE TABLE IF NOT EXISTS research_findings (
    id          SERIAL PRIMARY KEY,
    created_at  TIMESTAMPTZ DEFAULT NOW(),
    category    TEXT,
    finding     TEXT,
    metric      FLOAT,
    p_value     FLOAT,
    metadata    JSONB
);

SELECT create_hypertable('lmp_prices',    'timestamp_utc', if_not_exists => TRUE);
SELECT create_hypertable('system_load',   'timestamp_utc', if_not_exists => TRUE);
SELECT create_hypertable('generation_mix','timestamp_utc', if_not_exists => TRUE);
SELECT create_hypertable('curtailment',   'timestamp_utc', if_not_exists => TRUE);
SELECT create_hypertable('node_features', 'timestamp_utc', if_not_exists => TRUE);
SELECT create_hypertable('model_predictions','timestamp_utc', if_not_exists => TRUE);

CREATE INDEX IF NOT EXISTS idx_lmp_node ON lmp_prices (node_id, timestamp_utc DESC);
CREATE INDEX IF NOT EXISTS idx_features_node ON node_features (node_id, timestamp_utc DESC);
CREATE INDEX IF NOT EXISTS idx_predictions_node ON model_predictions (node_id, timestamp_utc DESC);
