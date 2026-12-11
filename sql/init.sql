-- Idempotent migration; safe on an existing PostgreSQL volume.
CREATE TABLE IF NOT EXISTS sentiment_predictions (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    output_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    domain TEXT NOT NULL CHECK (domain IN ('esports', 'football', 'music')),
    message TEXT NOT NULL,
    clean_message TEXT NOT NULL,
    source_timestamp TEXT NOT NULL,
    collected_at TIMESTAMPTZ NOT NULL,
    produced_at TIMESTAMPTZ,
    kafka_timestamp TIMESTAMPTZ NOT NULL,
    processed_at TIMESTAMPTZ NOT NULL,
    db_written_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    label SMALLINT NOT NULL CHECK (label IN (0, 1, 2)),
    sentiment TEXT NOT NULL,
    confidence DOUBLE PRECISION NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
    probabilities JSONB NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    run_id TEXT,
    run_scope TEXT GENERATED ALWAYS AS (coalesce(run_id, '')) STORED,
    source_topic TEXT NOT NULL,
    source_partition INTEGER NOT NULL,
    source_offset BIGINT NOT NULL,
    output_kafka_topic TEXT NOT NULL,
    output_kafka_partition INTEGER NOT NULL,
    output_kafka_offset BIGINT NOT NULL,
    CONSTRAINT sentiment_label_mapping CHECK (
        (label = 0 AND sentiment = 'positive') OR
        (label = 1 AND sentiment = 'negative') OR
        (label = 2 AND sentiment = 'neutral')
    ),
    CONSTRAINT sentiment_event_unique UNIQUE (output_id, model_name, model_version, run_scope)
);

CREATE INDEX IF NOT EXISTS sentiment_predictions_video_idx
    ON sentiment_predictions (video_id, kafka_timestamp DESC);
CREATE INDEX IF NOT EXISTS sentiment_predictions_domain_time_idx
    ON sentiment_predictions (domain, kafka_timestamp DESC);
CREATE INDEX IF NOT EXISTS sentiment_predictions_run_idx
    ON sentiment_predictions (run_scope, model_name);
CREATE INDEX IF NOT EXISTS sentiment_predictions_sentiment_time_idx
    ON sentiment_predictions (sentiment, kafka_timestamp DESC);
