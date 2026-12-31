-- Resolve a winning revision independently for each query and event.
-- Preserve all-null groups and probes with no surviving event.
WITH winners AS (
    SELECT p.query_id, r.event_id, r.deleted, r.value
    FROM probes p
    JOIN revisions r
      ON p.entity = r.entity
     AND r.event_time BETWEEN p.event_start AND p.event_cutoff
     AND r.available_at <= p.known_at
    QUALIFY row_number() OVER (
        PARTITION BY p.query_id, r.event_id ORDER BY r.revision DESC
    ) = 1
)
SELECT p.query_id, count(w.event_id) AS window_count, count(w.value) AS window_valid,
       sum(w.value) AS window_sum
FROM probes p
LEFT JOIN winners w ON w.query_id = p.query_id AND NOT w.deleted
GROUP BY p.query_id
ORDER BY p.query_id
