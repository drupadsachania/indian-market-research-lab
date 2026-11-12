-- v6: end-of-day futures & options (slim subset; see settings.yaml fo_slim)
CREATE TABLE IF NOT EXISTS fo_bars (
    contract_id         VARCHAR NOT NULL,   -- <type>:<underlying>:<expiry>:<strike>:<CE|PE|FUT>
    obs_date            DATE NOT NULL,
    source_id           VARCHAR NOT NULL,
    instrument_type     VARCHAR NOT NULL,   -- IDF index future | STF stock future | IDO index option
    underlying          VARCHAR NOT NULL,
    expiry              DATE NOT NULL,
    strike              DOUBLE,
    option_type         VARCHAR,            -- CE | PE | NULL for futures
    open                DOUBLE,
    high                DOUBLE,
    low                 DOUBLE,
    close               DOUBLE,
    settle              DOUBLE,             -- exchange settlement price
    underlying_price    DOUBLE,
    open_interest       BIGINT,             -- in units (shares/index units), not contracts
    oi_change           BIGINT,
    volume              BIGINT,
    turnover            DOUBLE,
    trades              BIGINT,
    lot_size            BIGINT,
    retrieved_at_utc    TIMESTAMP NOT NULL,
    quality_status      VARCHAR NOT NULL,
    raw_file_id         VARCHAR NOT NULL,
    processing_version  VARCHAR NOT NULL,
    PRIMARY KEY (contract_id, obs_date, source_id)
);
