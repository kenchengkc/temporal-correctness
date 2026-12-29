-- Resolve each event before filtering deletions, then rank surviving events.
WITH winners AS (
    SELECT p.query_id, r.source_row, r.event_id, r.event_time, r.deleted,
           abs(r.event_time::HUGEINT - p.target::HUGEINT) AS distance
    FROM probes p
    JOIN revisions r
      ON p.entity = r.entity
     AND r.event_time <= p.event_cutoff
     AND r.available_at <= p.known_at
    QUALIFY row_number() OVER (
        PARTITION BY p.query_id, r.event_id ORDER BY r.revision DESC, r.source_row
    ) = 1
),
closest AS (
    SELECT * FROM winners
    WHERE NOT deleted
    QUALIFY row_number() OVER (
        PARTITION BY query_id ORDER BY distance, event_time DESC, event_id DESC
    ) = 1
)
SELECT p.query_id, c.source_row, c.distance
FROM probes p LEFT JOIN closest c USING (query_id)
ORDER BY p.query_id
