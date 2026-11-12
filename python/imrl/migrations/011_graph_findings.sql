-- v11: what the graph engine flagged on each snapshot (strong / changing / breakdown / cluster / cross-sector).
CREATE TABLE IF NOT EXISTS graph_findings (
    snapshot_date       DATE NOT NULL,
    kind                VARCHAR NOT NULL,
    subject             VARCHAR NOT NULL,
    detail              VARCHAR NOT NULL,
    metric              DOUBLE,
    n                   INTEGER,
    method_version      VARCHAR NOT NULL
);
