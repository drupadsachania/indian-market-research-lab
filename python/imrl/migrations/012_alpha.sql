-- v12: Phase 6 opportunity research (alpha-v1).
-- Signals are registered once; a changed definition needs a new id. Runs append; nothing is updated.
CREATE TABLE IF NOT EXISTS alpha_signals (
    signal_id           VARCHAR NOT NULL,
    universe            VARCHAR NOT NULL,     -- stocks | sectors
    definition          VARCHAR NOT NULL,
    sign                INTEGER NOT NULL,     -- literature-predicted direction
    source              VARCHAR NOT NULL,
    spec_sha256         VARCHAR NOT NULL,
    registered_at_utc   TIMESTAMP NOT NULL,
    PRIMARY KEY (signal_id, universe)
);

CREATE TABLE IF NOT EXISTS alpha_runs (
    run_id              VARCHAR PRIMARY KEY,
    run_at_utc          TIMESTAMP NOT NULL,
    data_as_of          DATE,
    config_sha256       VARCHAR NOT NULL,     -- hash of config/alpha.yaml used
    method_version      VARCHAR NOT NULL,
    n_tests             INTEGER NOT NULL      -- N for multiple testing and the Deflated Sharpe Ratio
);

CREATE TABLE IF NOT EXISTS alpha_results (
    run_id              VARCHAR NOT NULL,
    signal_id           VARCHAR NOT NULL,
    universe            VARCHAR NOT NULL,
    horizon             VARCHAR NOT NULL,     -- weekly | monthly
    sample              VARCHAR NOT NULL,     -- in_sample | out_of_sample | full
    start_date          DATE,                 -- first signal date
    end_date            DATE,                 -- last exit date
    n_periods           INTEGER,
    mean_universe_ret   DOUBLE,               -- equal-weight universe return per period
    mean_ic             DOUBLE,               -- Spearman rank IC, mean over periods
    ic_t                DOUBLE,
    ic_p                DOUBLE,               -- two-sided
    ic_q                DOUBLE,               -- BH across all tests: in-sample two-sided; out-of-sample one-sided in the in-sample sign
    ic_hit              DOUBLE,               -- share of periods with IC > 0
    leg                 VARCHAR,              -- top | bottom quintile, chosen by the in-sample IC sign
    gross_excess        DOUBLE,               -- leg minus universe, per period, before costs
    net_excess          DOUBLE,               -- after the cost of turnover
    net_se              DOUBLE,
    net_t               DOUBLE,
    net_p               DOUBLE,               -- two-sided
    net_ci_low          DOUBLE,
    net_ci_high         DOUBLE,
    net_hit             DOUBLE,               -- share of periods with net excess > 0
    excess_vs_bench     DOUBLE,               -- leg after costs minus Nifty 500, per period
    turnover            DOUBLE,               -- mean one-way turnover per rebalance
    cost                DOUBLE,               -- mean cost per rebalance
    ann_net_excess      DOUBLE,               -- net_excess x periods per year
    ann_ir              DOUBLE,               -- annualised mean / sd of net excess
    q_excess            DOUBLE[],             -- mean excess by quintile, Q1..Q5, before costs
    se_method           VARCHAR
);

CREATE TABLE IF NOT EXISTS alpha_verdicts (
    run_id              VARCHAR NOT NULL,
    signal_id           VARCHAR NOT NULL,
    universe            VARCHAR NOT NULL,
    horizon             VARCHAR NOT NULL,
    status              VARCHAR NOT NULL,     -- validated_oos | weakened_oos | candidate_oos (post-hoc) | failed_oos | not_significant | insufficient_data
    economic            VARCHAR NOT NULL,     -- out-of-sample net of costs: net_positive_significant | net_positive_not_significant | net_negative | n/a
    explanation         VARCHAR NOT NULL,
    psr                 DOUBLE,               -- P(true Sharpe of net excess > 0), full sample
    dsr                 DOUBLE,               -- Deflated Sharpe Ratio over all n_tests
    leg                 VARCHAR
);

CREATE TABLE IF NOT EXISTS alpha_periods (
    run_id              VARCHAR NOT NULL,
    signal_id           VARCHAR NOT NULL,
    universe            VARCHAR NOT NULL,
    horizon             VARCHAR NOT NULL,
    signal_date         DATE NOT NULL,
    entry_date          DATE NOT NULL,
    exit_date           DATE NOT NULL,
    n                   INTEGER,
    ic                  DOUBLE,
    q_excess            DOUBLE[],
    universe_ret        DOUBLE,
    bench_ret           DOUBLE,
    leg_cost            DOUBLE
);

CREATE TABLE IF NOT EXISTS alpha_board (
    run_id              VARCHAR NOT NULL,
    as_of               DATE NOT NULL,
    universe            VARCHAR NOT NULL,
    horizon             VARCHAR NOT NULL,
    evidence_level      VARCHAR NOT NULL,     -- validated_oos | weakened_oos | candidate_oos
    rank                INTEGER NOT NULL,
    instrument_id       VARCHAR NOT NULL,
    name                VARCHAR,
    composite           DOUBLE,               -- mean of signal percentiles (0-1), direction applied
    percentiles         VARCHAR,              -- JSON {signal: percentile}
    median_turnover     DOUBLE,
    daily_vol           DOUBLE,
    round_trip_cost     DOUBLE,
    signals_used        VARCHAR
);

-- Locked forward baskets: written once, before the entry session, never updated (JSON copy read-only).
CREATE TABLE IF NOT EXISTS alpha_baskets (
    basket_id           VARCHAR PRIMARY KEY,
    created_at_utc      TIMESTAMP NOT NULL,
    signal_date         DATE NOT NULL,
    universe            VARCHAR NOT NULL,
    horizon             VARCHAR NOT NULL,
    horizon_sessions    INTEGER NOT NULL,
    evidence_level      VARCHAR NOT NULL,
    signals_used        VARCHAR NOT NULL,
    members             VARCHAR NOT NULL,     -- JSON list of instrument ids (equal weight)
    universe_members    VARCHAR NOT NULL,     -- JSON list: the comparison universe
    expected_net_excess DOUBLE,               -- mean out-of-sample net excess per period of the signals used
    expected_ci_low     DOUBLE,
    expected_ci_high    DOUBLE,
    est_cost            DOUBLE,               -- round-trip cost charged on scoring
    method_version      VARCHAR NOT NULL,
    content_sha256      VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS alpha_basket_outcomes (
    basket_id           VARCHAR NOT NULL,
    scored_at_utc       TIMESTAMP NOT NULL,
    entry_date          DATE NOT NULL,
    exit_date           DATE NOT NULL,
    n_members_scored    INTEGER,
    basket_ret          DOUBLE,
    universe_ret        DOUBLE,
    bench_ret           DOUBLE,
    gross_excess        DOUBLE,
    net_excess          DOUBLE,
    within_expected_ci  BOOLEAN
);

CREATE TABLE IF NOT EXISTS alpha_ipo (
    run_id              VARCHAR NOT NULL,
    segment             VARCHAR NOT NULL,     -- Main board | SME
    day1_bucket         VARCHAR NOT NULL,     -- weak | middle | strong | all  (listing-day close vs open, terciles)
    bucket_bounds       VARCHAR,
    horizon             VARCHAR NOT NULL,     -- 1m | 3m after the day-1 close
    sample              VARCHAR NOT NULL,     -- in_sample | out_of_sample | full
    n                   INTEGER,
    n_months            INTEGER,              -- listing-month clusters
    mean_excess         DOUBLE,               -- vs Nifty 500, before costs
    net_excess          DOUBLE,               -- after one round trip (fees + spread)
    median_excess       DOUBLE,
    se                  DOUBLE,
    p_value             DOUBLE,
    ci_low              DOUBLE,
    ci_high             DOUBLE,
    hit_rate            DOUBLE,
    p10                 DOUBLE,
    p90                 DOUBLE
);
