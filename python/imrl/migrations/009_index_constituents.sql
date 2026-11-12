-- v9: index constituents from NSE's published lists. One row per (snapshot file, symbol), so
-- membership history accumulates; the latest snapshot per index is the current membership.
CREATE TABLE IF NOT EXISTS index_constituents (
    index_id            VARCHAR NOT NULL,     -- instrument_id of the index, e.g. NSE_IDX:NIFTY_500
    snapshot_utc        TIMESTAMP NOT NULL,   -- retrieval time of the list
    symbol              VARCHAR NOT NULL,
    isin                VARCHAR,
    company_name        VARCHAR NOT NULL,
    industry            VARCHAR,
    series              VARCHAR,
    raw_file_id         VARCHAR NOT NULL,
    PRIMARY KEY (raw_file_id, symbol)
);
