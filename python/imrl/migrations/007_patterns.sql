-- v7: pattern research registry (Phase 4).
-- Hypotheses are registered once and never modified: a changed definition must get a new id.
-- Each run appends results; old runs are kept so the history of every verdict is visible.
CREATE TABLE IF NOT EXISTS pattern_hypotheses (
    hypothesis_id       VARCHAR PRIMARY KEY,
    family              VARCHAR NOT NULL,
    title               VARCHAR NOT NULL,
    definition          VARCHAR NOT NULL,     -- exact computation: outcome, condition, horizon, sample
    effect_label        VARCHAR NOT NULL,
    alternatives        VARCHAR NOT NULL,     -- alternative explanations (newline separated)
    limitations         VARCHAR NOT NULL,
    data_status         VARCHAR NOT NULL,     -- available | unavailable
    spec_sha256         VARCHAR NOT NULL,
    registered_at_utc   TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS pattern_runs (
    run_id              VARCHAR PRIMARY KEY,
    run_at_utc          TIMESTAMP NOT NULL,
    data_as_of          DATE,
    split_date          DATE NOT NULL,
    short_split_date    DATE NOT NULL,
    method_version      VARCHAR NOT NULL,
    n_hypotheses        INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS pattern_results (
    run_id              VARCHAR NOT NULL,
    hypothesis_id       VARCHAR NOT NULL,
    sample              VARCHAR NOT NULL,     -- in_sample | out_of_sample | full | year:YYYY
    start_date          DATE,
    end_date            DATE,
    n                   INTEGER,
    n_condition         INTEGER,              -- observations where the condition holds (dummy = 1)
    n_effective         DOUBLE,               -- n_condition / horizon for overlapping outcomes
    effect              DOUBLE,
    se                  DOUBLE,
    t_stat              DOUBLE,
    p_value             DOUBLE,               -- two-sided (in/full); one-sided in IS direction (out_of_sample)
    q_value             DOUBLE,               -- Benjamini-Hochberg within family (in_sample only)
    ci_low              DOUBLE,
    ci_high             DOUBLE,
    boot_low            DOUBLE,
    boot_high           DOUBLE,
    mean_condition      DOUBLE,
    mean_other          DOUBLE,
    se_method           VARCHAR
);

CREATE TABLE IF NOT EXISTS pattern_verdicts (
    run_id              VARCHAR NOT NULL,
    hypothesis_id       VARCHAR NOT NULL,
    status              VARCHAR NOT NULL,     -- validated_oos | weakened_oos | failed_oos | not_significant
                                              -- | insufficient_data | data_unavailable
    explanation         VARCHAR NOT NULL
);
