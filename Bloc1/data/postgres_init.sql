CREATE SCHEMA IF NOT EXISTS screening;

CREATE TABLE IF NOT EXISTS screening.pipeline_runs (
    run_id VARCHAR(64) PRIMARY KEY,
    started_at TIMESTAMP NOT NULL,
    finished_at TIMESTAMP NOT NULL,
    raw_rows BIGINT NOT NULL,
    raw_columns INTEGER NOT NULL,
    codebook_variables INTEGER NOT NULL,
    selected_variables INTEGER NOT NULL,
    interim_rows BIGINT NOT NULL,
    interim_columns INTEGER NOT NULL,
    processed_rows BIGINT NOT NULL,
    processed_columns INTEGER NOT NULL,
    rows_removed_by_cleaning_rules BIGINT NOT NULL,
    status VARCHAR(20) NOT NULL
);

CREATE TABLE IF NOT EXISTS screening.selected_variables (
    variable VARCHAR(64) PRIMARY KEY,
    clean_name VARCHAR(128),
    data_type VARCHAR(40),
    role VARCHAR(40) NOT NULL,
    label TEXT
);
