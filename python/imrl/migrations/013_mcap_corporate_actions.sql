-- v13: market capitalisation and corporate actions from NSE's daily PR archive (PRddmmyy.zip).
-- market_cap_daily: one row per security per file (mcapddmmyyyy.csv; the file starts in 2023-24).
CREATE TABLE IF NOT EXISTS market_cap_daily (
    obs_date            DATE NOT NULL,        -- the file's trade date
    symbol              VARCHAR NOT NULL,
    series              VARCHAR NOT NULL,
    security_name       VARCHAR,
    category            VARCHAR,              -- Listed | Permitted (to trade) | ...
    last_trade_date     DATE,
    face_value          DOUBLE,
    issue_size          DOUBLE,               -- shares issued
    close               DOUBLE,
    market_cap          DOUBLE,               -- rupees, NSE's own figure (latest available price x issue size)
    raw_file_id         VARCHAR NOT NULL,
    PRIMARY KEY (obs_date, symbol, series)
);

-- Every sighting of a corporate action in a daily bc file. NSE lists each action on several days before
-- its ex-date, sometimes with corrected text, so sightings are kept and the latest one wins (see dividends).
CREATE TABLE IF NOT EXISTS corporate_action_sightings (
    file_date           DATE NOT NULL,
    symbol              VARCHAR NOT NULL,
    series              VARCHAR NOT NULL,
    security            VARCHAR,
    record_date         DATE,
    bc_start            DATE,
    bc_end              DATE,
    ex_date             DATE,
    purpose             VARCHAR NOT NULL,
    kind                VARCHAR NOT NULL,     -- dividend | bonus | split | rights | buyback | interest | other
    amount              DOUBLE,               -- dividend: rupees per share summed over components; NULL if not parseable
    raw_file_id         VARCHAR NOT NULL,
    PRIMARY KEY (file_date, symbol, series, ex_date, purpose)
);

ALTER TABLE alpha_board ADD COLUMN IF NOT EXISTS market_cap DOUBLE;
