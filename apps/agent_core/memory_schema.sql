CREATE TABLE IF NOT EXISTS memory_dirty (
    path TEXT PRIMARY KEY,
    updated_at TIMESTAMP NOT NULL DEFAULT now()
);
