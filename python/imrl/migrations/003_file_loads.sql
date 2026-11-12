-- v3: one row per (raw file, loader version): what happened when it was parsed into tables
CREATE TABLE IF NOT EXISTS file_loads (
    raw_file_id      VARCHAR NOT NULL,
    loader           VARCHAR NOT NULL,
    loader_version   VARCHAR NOT NULL,
    status           VARCHAR NOT NULL,      -- loaded | rejected
    obs_date         DATE,
    rows_in_file     INTEGER,
    rows_mapped      INTEGER,               -- rows matching the instrument master
    rows_inserted    INTEGER,
    rows_existing    INTEGER,               -- identical rows already present (idempotent re-load)
    detail           VARCHAR,
    run_id           VARCHAR,
    loaded_at_utc    TIMESTAMP NOT NULL,
    PRIMARY KEY (raw_file_id, loader, loader_version)
);
