-- v14: Roughness Forecaster v1 tables (board_meetings, pr_announcements, price_band_hits, pr_file_status, roughness_forecasts).
CREATE TABLE IF NOT EXISTS board_meetings (
    file_date           DATE NOT NULL,
    symbol              VARCHAR NOT NULL,
    meeting_date        DATE NOT NULL,
    purpose_hash        VARCHAR NOT NULL,
    instrument_id       VARCHAR,
    purpose_text        VARCHAR NOT NULL,
    is_results          BOOLEAN NOT NULL,
    raw_file_id         VARCHAR NOT NULL,
    loader_version      VARCHAR NOT NULL,
    PRIMARY KEY (file_date, symbol, meeting_date, purpose_hash)
);

CREATE TABLE IF NOT EXISTS pr_announcements (
    file_date           DATE NOT NULL,
    symbol              VARCHAR NOT NULL,
    text_hash           VARCHAR NOT NULL,
    instrument_id       VARCHAR,
    text                VARCHAR NOT NULL,
    subcategory         VARCHAR NOT NULL,
    is_routine          BOOLEAN NOT NULL,
    raw_file_id         VARCHAR NOT NULL,
    loader_version      VARCHAR NOT NULL,
    PRIMARY KEY (file_date, symbol, text_hash)
);

CREATE TABLE IF NOT EXISTS price_band_hits (
    file_date           DATE NOT NULL,
    symbol              VARCHAR NOT NULL,
    series              VARCHAR NOT NULL,
    side                VARCHAR NOT NULL,
    raw_file_id         VARCHAR NOT NULL,
    loader_version      VARCHAR NOT NULL,
    PRIMARY KEY (file_date, symbol, series)
);

CREATE TABLE IF NOT EXISTS pr_file_status (
    file_date           DATE NOT NULL,
    member              VARCHAR NOT NULL,      -- an | bm | bh
    generated_at_ist    TIMESTAMP,
    rows                INTEGER NOT NULL,
    bytes               BIGINT NOT NULL,
    status              VARCHAR NOT NULL,      -- loaded | thin | empty | missing
    raw_file_id         VARCHAR NOT NULL,
    loader_version      VARCHAR NOT NULL,
    PRIMARY KEY (file_date, member)
);

CREATE TABLE IF NOT EXISTS roughness_forecasts (
    made_at_utc         TIMESTAMP NOT NULL,
    session_date        DATE NOT NULL,
    instrument_id       VARCHAR NOT NULL,
    layer               VARCHAR NOT NULL,
    model_version       VARCHAR NOT NULL,
    range_median        DOUBLE NOT NULL,
    times_normal        DOUBLE NOT NULL,
    range_p10           DOUBLE,
    range_p90           DOUBLE,
    p_double            DOUBLE,
    drivers             VARCHAR NOT NULL,
    calendar_state      VARCHAR NOT NULL,
    PRIMARY KEY (session_date, instrument_id, layer, model_version, made_at_utc)
);
