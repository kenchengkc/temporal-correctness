-- One probe per query_id, one input position per source_row. Unknown
-- availability fails the inequality. The engine validates conflicts separately.
WITH visible AS (
    SELECT q.query_id, r.source_row, r.event_id, r.event_time, r.deleted
    FROM probes AS q
    JOIN revisions AS r
      ON r.entity = q.entity
     AND r.event_time <= q.event_cutoff
     AND r.available_at <= q.known_at
    QUALIFY row_number() OVER (
        PARTITION BY q.query_id, r.event_id
        ORDER BY r.revision DESC, r.source_row ASC
    ) = 1
),
winners AS (
    SELECT query_id, source_row
    FROM visible
    -- Earlier filtering would resurrect a revision hidden by a deletion.
    WHERE NOT deleted
    QUALIFY row_number() OVER (
        PARTITION BY query_id
        ORDER BY event_time DESC, event_id DESC
    ) = 1
)
SELECT w.source_row
FROM probes AS q
LEFT JOIN winners AS w USING (query_id)
ORDER BY q.query_id;
