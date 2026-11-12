-- v5: per-day attributes of capital-market (bhavcopy) bars that price_bars doesn't hold
CREATE TABLE IF NOT EXISTS cm_bar_extras (
    instrument_id         VARCHAR NOT NULL,
    obs_date              DATE NOT NULL,
    source_id             VARCHAR NOT NULL,
    symbol                VARCHAR NOT NULL,   -- ticker on that day (symbols change; ISIN identifies)
    series                VARCHAR NOT NULL,
    isin                  VARCHAR NOT NULL,
    prev_close_published  DOUBLE,             -- exchange's previous close; adjusted on ex-dates
    last_price            DOUBLE,
    trades                BIGINT,
    PRIMARY KEY (instrument_id, obs_date, source_id)
);
