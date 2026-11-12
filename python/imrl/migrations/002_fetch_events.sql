-- v2: every fetch attempt recorded by the fetcher's manifest (archived or not)
CREATE TABLE IF NOT EXISTS fetch_events (
    event_id          VARCHAR PRIMARY KEY,
    source_id         VARCHAR NOT NULL,
    target_date       DATE NOT NULL,
    url               VARCHAR NOT NULL,
    outcome           VARCHAR NOT NULL,   -- archived | duplicate_content | not_published | invalid_content | failed
    http_status       INTEGER,
    file_id           VARCHAR,
    local_path        VARCHAR,
    size_bytes        BIGINT,
    retrieved_at_utc  TIMESTAMP NOT NULL,
    detail            VARCHAR,
    fetcher_version   VARCHAR,
    imported_at_utc   TIMESTAMP NOT NULL
);
