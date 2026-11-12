-- IMRL schema v1. All *_utc columns are naive UTC timestamps; obs_date is the exchange-local date.
CREATE TABLE IF NOT EXISTS schema_version (
    version         INTEGER NOT NULL,
    applied_at_utc  TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS sources (
    source_id           VARCHAR PRIMARY KEY,
    name                VARCHAR NOT NULL,
    owner               VARCHAR,
    url                 VARCHAR,
    method              VARCHAR NOT NULL,
    expected_frequency  VARCHAR NOT NULL,
    automatable         BOOLEAN NOT NULL,
    status              VARCHAR NOT NULL,
    limitations         VARCHAR,
    last_checked        DATE
);

CREATE TABLE IF NOT EXISTS source_checks (       -- availability history, appended by fetchers
    source_id       VARCHAR NOT NULL,
    checked_at_utc  TIMESTAMP NOT NULL,
    url             VARCHAR,
    http_status     INTEGER,
    ok              BOOLEAN NOT NULL,
    detail          VARCHAR
);

CREATE TABLE IF NOT EXISTS instruments (
    instrument_id   VARCHAR PRIMARY KEY,
    name            VARCHAR NOT NULL,
    asset_class     VARCHAR NOT NULL,
    category        VARCHAR,
    exchange        VARCHAR,
    source_id       VARCHAR,
    source_symbol   VARCHAR NOT NULL,
    isin            VARCHAR,
    currency        VARCHAR NOT NULL,
    frequency       VARCHAR NOT NULL,
    active          BOOLEAN NOT NULL,
    notes           VARCHAR
);

CREATE TABLE IF NOT EXISTS raw_files (           -- immutable originals, content-addressed
    file_id           VARCHAR PRIMARY KEY,       -- sha256 of the bytes
    source_id         VARCHAR NOT NULL,
    original_url      VARCHAR,
    original_name     VARCHAR NOT NULL,
    local_path        VARCHAR NOT NULL,          -- relative to the repository root
    size_bytes        BIGINT NOT NULL,
    retrieved_at_utc  TIMESTAMP NOT NULL,
    content_type      VARCHAR
);

CREATE TABLE IF NOT EXISTS price_bars (          -- daily EOD bars (indices, stocks, ETFs)
    instrument_id       VARCHAR NOT NULL,
    obs_date            DATE NOT NULL,
    open                DOUBLE,
    high                DOUBLE,
    low                 DOUBLE,
    close               DOUBLE,
    volume              DOUBLE,
    turnover            DOUBLE,
    source_id           VARCHAR NOT NULL,
    frequency           VARCHAR NOT NULL,
    published_at_utc    TIMESTAMP,
    retrieved_at_utc    TIMESTAMP NOT NULL,
    quality_status      VARCHAR NOT NULL,
    raw_file_id         VARCHAR NOT NULL,
    processing_version  VARCHAR NOT NULL,
    PRIMARY KEY (instrument_id, obs_date, source_id)
);

CREATE TABLE IF NOT EXISTS observations (        -- long format: NAVs, yields, macro series
    series_id           VARCHAR NOT NULL,
    obs_date            DATE NOT NULL,           -- period the value refers to
    vintage             DATE NOT NULL,           -- release date; revisions add rows, never overwrite
    value               DOUBLE,
    unit                VARCHAR,
    source_id           VARCHAR NOT NULL,
    frequency           VARCHAR NOT NULL,        -- native frequency, never resampled here
    published_at_utc    TIMESTAMP,
    retrieved_at_utc    TIMESTAMP NOT NULL,
    quality_status      VARCHAR NOT NULL,
    raw_file_id         VARCHAR NOT NULL,
    processing_version  VARCHAR NOT NULL,
    PRIMARY KEY (series_id, obs_date, vintage, source_id)
);

CREATE TABLE IF NOT EXISTS job_runs (
    run_id          VARCHAR PRIMARY KEY,
    job_name        VARCHAR NOT NULL,
    run_key         VARCHAR NOT NULL,
    status          VARCHAR NOT NULL,            -- running | succeeded | failed | interrupted
    started_at_utc  TIMESTAMP NOT NULL,
    finished_at_utc TIMESTAMP,
    pid             INTEGER,
    detail          VARCHAR
);

CREATE TABLE IF NOT EXISTS quality_issues (
    issue_id         VARCHAR PRIMARY KEY,
    run_id           VARCHAR,
    check_name       VARCHAR NOT NULL,
    table_name       VARCHAR NOT NULL,
    severity         VARCHAR NOT NULL,           -- error | warning | info
    record_key       VARCHAR,
    detail           VARCHAR,
    detected_at_utc  TIMESTAMP NOT NULL
);
