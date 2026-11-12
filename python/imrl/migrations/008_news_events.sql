-- v8: news and event intelligence (Phase 5).
-- news_items: one row per distinct feed item (headline, publisher summary, link, timestamps only).
CREATE TABLE IF NOT EXISTS news_items (
    item_id             VARCHAR PRIMARY KEY,   -- sha256(source_id | guid or link or title+pubDate)[:32]
    source_id           VARCHAR NOT NULL,
    title               VARCHAR NOT NULL,
    summary             VARCHAR,               -- publisher-provided description, tags stripped, <= 1,000 chars
    link                VARCHAR,
    guid                VARCHAR,
    published_at_utc    TIMESTAMP,             -- NULL if the feed gave no parsable date
    published_precision VARCHAR,               -- second | day | none
    published_raw       VARCHAR,
    first_seen_utc      TIMESTAMP NOT NULL,    -- retrieval time of the first snapshot containing it
    raw_file_id         VARCHAR NOT NULL,      -- that snapshot (provenance)
    loader_version      VARCHAR NOT NULL
);

-- events: the machine interpretation of an item, append-only per extractor version.
CREATE TABLE IF NOT EXISTS events (
    item_id                 VARCHAR NOT NULL,
    extractor_version       VARCHAR NOT NULL,
    category                VARCHAR NOT NULL,
    subcategory             VARCHAR,
    event_date              DATE,             -- IST date; = publication date unless stated otherwise
    event_date_basis        VARCHAR NOT NULL, -- publication | announcement
    session_date            DATE,             -- first NSE session the item could affect (after 15:30 IST -> next)
    source_id               VARCHAR NOT NULL,
    source_reliability      VARCHAR NOT NULL, -- official | secondary (property of the SOURCE)
    sentiment_label         VARCHAR,          -- positive | negative | neutral (FinBERT); NULL if unavailable
    sentiment_positive      DOUBLE,
    sentiment_negative      DOUBLE,
    sentiment_neutral       DOUBLE,
    sentiment_model         VARCHAR,          -- model id @ revision, or 'unavailable: <reason>'
    direction               VARCHAR NOT NULL, -- positive | negative | neutral | unclear (potential impact)
    interpretation_confidence VARCHAR NOT NULL, -- low | medium | high (property of the INTERPRETATION)
    evidence                VARCHAR NOT NULL, -- rules and keywords that fired, model scores
    created_at_utc          TIMESTAMP NOT NULL,
    PRIMARY KEY (item_id, extractor_version)
);

CREATE TABLE IF NOT EXISTS event_entities (
    item_id             VARCHAR NOT NULL,
    extractor_version   VARCHAR NOT NULL,
    entity_type         VARCHAR NOT NULL,     -- stock | sector | index | macro | commodity | currency | regulator
    entity_id           VARCHAR NOT NULL,     -- instrument_id, NSE symbol, or a config key
    match_text          VARCHAR,
    match_method        VARCHAR NOT NULL      -- nse_link_symbol | symbol | alias | keyword
);

-- event_reviews: independent second opinion (scheduled Claude Code task). Never overwrites events.
CREATE TABLE IF NOT EXISTS event_reviews (
    review_id           VARCHAR PRIMARY KEY,
    item_id             VARCHAR NOT NULL,
    extractor_version   VARCHAR NOT NULL,
    batch_id            VARCHAR NOT NULL,
    reviewed_at_utc     TIMESTAMP NOT NULL,
    reviewer            VARCHAR NOT NULL,
    agrees              BOOLEAN NOT NULL,     -- agrees with category AND direction
    category            VARCHAR NOT NULL,
    direction           VARCHAR NOT NULL,
    confidence          VARCHAR NOT NULL,
    entities            VARCHAR,              -- reviewer's entity list (JSON), if it differs
    rationale           VARCHAR NOT NULL,
    content_sha256      VARCHAR NOT NULL      -- hash of the imported review file
);

-- market relationship graph snapshots (NetworkX in memory, persisted here).
CREATE TABLE IF NOT EXISTS graph_nodes (
    snapshot_date       DATE NOT NULL,
    node_id             VARCHAR NOT NULL,
    node_type           VARCHAR NOT NULL,     -- index | sector | etf | commodity | bond | stock | event | macro
    label               VARCHAR NOT NULL,
    attrs               VARCHAR,              -- JSON
    method_version      VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS graph_edges (
    snapshot_date       DATE NOT NULL,
    src                 VARCHAR NOT NULL,
    dst                 VARCHAR NOT NULL,
    relation            VARCHAR NOT NULL,     -- correlation | underlying | sector_exposure | event_association | transmission
    basis               VARCHAR NOT NULL,     -- observed | hypothesised
    weight              DOUBLE,
    "window"            INTEGER,
    n                   INTEGER,
    attrs               VARCHAR,              -- JSON (evidence, percentile, change vs previous snapshot)
    method_version      VARCHAR NOT NULL
);
