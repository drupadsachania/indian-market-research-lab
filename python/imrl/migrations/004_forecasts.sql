-- v4: forecast accountability. Forecasts are append-only; outcomes live in a separate table.
CREATE TABLE IF NOT EXISTS forecasts (
    forecast_id         VARCHAR PRIMARY KEY,
    created_at_utc      TIMESTAMP NOT NULL,
    locks_before_utc    TIMESTAMP NOT NULL,   -- event start: a forecast must be created before this
    event               VARCHAR NOT NULL,
    instrument          VARCHAR NOT NULL,     -- instrument_id or exact source name
    horizon             VARCHAR NOT NULL,
    reference_date      DATE NOT NULL,        -- baseline observation
    reference_value     DOUBLE NOT NULL,
    target_date         DATE NOT NULL,
    direction           VARCHAR NOT NULL,     -- up | down | outperform | none
    range_low           DOUBLE,               -- expected return range (fraction), if justified
    range_high          DOUBLE,
    probability         DOUBLE,               -- NULL unless a stated method supports it
    probability_method  VARCHAR,
    confidence          VARCHAR NOT NULL,     -- qualitative: low | medium | high
    evidence            VARCHAR NOT NULL,
    contrary_evidence   VARCHAR NOT NULL,
    limitations         VARCHAR NOT NULL,
    model_version       VARCHAR NOT NULL,
    content_sha256      VARCHAR NOT NULL      -- hash of the canonical JSON copy in storage/forecasts/
);

CREATE TABLE IF NOT EXISTS forecast_outcomes (
    forecast_id         VARCHAR NOT NULL,
    scored_at_utc       TIMESTAMP NOT NULL,
    actual_value        DOUBLE,
    actual_return       DOUBLE,
    direction_correct   BOOLEAN,
    in_range            BOOLEAN,
    brier               DOUBLE,
    source_file_id      VARCHAR,
    note                VARCHAR,
    PRIMARY KEY (forecast_id, scored_at_utc)
);
