-- v10: items exported for review, so a pending batch is never exported twice.
CREATE TABLE IF NOT EXISTS review_queue (
    item_id             VARCHAR NOT NULL,
    batch_id            VARCHAR NOT NULL,
    exported_at_utc     TIMESTAMP NOT NULL
);
