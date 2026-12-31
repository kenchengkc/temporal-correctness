-- Use Int64 ticks. Arrow timezone conversions can discard nanoseconds in DuckDB.
-- Validated histories, independent inclusive release intervals, one claim per query_id.
-- A revision is possible if it could have arrived and no higher revision must have.
WITH candidates AS (
    SELECT q.query_id, r.event_id, r.event_time, r.revision, r.deleted,
           r.event_id = q.used_event_id AND r.revision = q.used_revision AS claimed,
           max(r.revision) FILTER (WHERE r.latest <= q.known_at)
               OVER (PARTITION BY q.query_id, r.event_id) AS required_revision
    FROM claims AS q
    JOIN revisions AS r
      ON r.entity = q.entity
     AND r.event_time <= q.event_cutoff
     AND r.earliest <= q.known_at
),
events AS (
    -- One event can disappear if nothing is required or a deletion could win.
    SELECT query_id, event_id, event_time,
           count(DISTINCT revision) FILTER (WHERE NOT deleted) AS live_rows,
           bool_or(claimed AND NOT deleted) AS claimed_live,
           bool_or(required_revision IS NULL OR deleted) AS may_disappear
    FROM candidates
    WHERE required_revision IS NULL OR revision >= required_revision
    GROUP BY query_id, event_id, event_time
),
winners AS (
    -- The newest event has no predecessors. Older events can win only if
    -- every event ahead of them can disappear at the same time.
    SELECT *
    FROM events
    QUALIFY bool_and(may_disappear) OVER (
        PARTITION BY query_id ORDER BY event_time DESC, event_id DESC
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ) IS NOT FALSE
),
outcomes AS (
    SELECT q.query_id, q.used_event_id IS NULL AS claimed_none,
           coalesce(bool_or(w.claimed_live), false) AS row_possible,
           coalesce(sum(w.live_rows), 0)::UBIGINT AS possible_rows,
           coalesce(bool_and(w.may_disappear), true) AS no_match_possible
    FROM claims AS q
    LEFT JOIN winners AS w USING (query_id)
    GROUP BY q.query_id, q.used_event_id
)
SELECT CASE
           WHEN NOT IF(claimed_none, no_match_possible, row_possible) THEN 'impossible'
           WHEN possible_rows + no_match_possible::UBIGINT = 1 THEN 'certain'
           ELSE 'ambiguous'
       END AS audit_status,
       possible_rows, no_match_possible
FROM outcomes
ORDER BY query_id;
