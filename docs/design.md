# How the indexes work

A probe asks for one entity's latest event by **E**, using releases known
by **K**. It returns a source row position or no match. Backtests often
set E = K. To track revisions to a quarter ending March 31, hold E at
March 31 and move K through September 25.

## Semantics before optimization

1. Keep rows for the entity with event time ≤ E and availability ≤ K.
   Set aside revisions with missing availability for a separate audit.
2. For each event keep the largest logical revision among those rows, even if
   it arrived first. An exact duplicate resolves to the first input position.
3. Discard winning tombstones. The largest remaining (event time, event ID)
   wins. A null payload is a legitimate match.

A deletion suppresses the event until a higher revision restores it.
Deleting B can make an older event A the answer again. Dropping tombstones
before step 2 would expose a stale B. Choosing by arrival time would let a
delayed old copy overwrite a correction.

All input is validated, even revisions that no current probe can see. Each
(entity, event ID) has an immutable event time. Copies of the same revision
must agree on time, availability, value and deletion. Keys are nonempty,
case-sensitive UTF-8 strings. Lexicographic comparison breaks time ties,
so "2" follows "10". Normalize keys before indexing if a different
collation is required.

## Shared preparation

[Compilation](../src/build.rs) sorts original positions by entity, event ID,
revision and input position. Equal revisions are adjacent. Validation can
keep the first copy and reject conflicting data without retaining all the
payloads. Within one entity, sort distinct events by (time, ID) and assign
dense ranks. The event cutoff now selects a prefix, including every event
tied at the cutoff.

The compiler sorts updates by activation tick, rank and decreasing
revision. It keeps the greatest revision seen for each rank and skips
any update that cannot raise it. Even if the event is already absent,
a higher tombstone must advance the maximum. All updates at a tick take
effect atomically.

## History keeps two clocks

[History](../src/history.rs) uses availability as the activation tick. A
persistent segment tree stores a live row at its event rank. Each effective
publication batch produces a root, sharing all unchanged subtrees with
previous roots. Processing a sorted batch together copies a shared ancestor
at most once. A full simultaneous load of 1,024 live events uses 1,023
internal nodes. The next isolated correction adds ten nodes.

A node consists of two 32-bit references. Zero denotes an empty subtree.
A nonzero reference at a leaf is the original position plus one. Elsewhere
it is an index into the append-only node array plus one. Empty parents
collapse to zero. The rank interval determines the meaning of each reference,
so no per-node tag, pointer or heap allocation is needed.

**Why lookup works.** Each leaf holds its event's highest released
revision if live, and is empty otherwise. This holds for the empty tree.
The compiler emits only winning updates. Path copying replaces exactly
their leaves, preserving the invariant after each batch.

Binary search selects the last root at or before K. Immutable event times
make the events through E a prefix. Searching the right child first finds
the greatest live rank in that prefix. If a partially covered right subtree
has no match, the first nonempty, fully covered left subtree guarantees a
hit. Lookup follows at most one boundary path and one successful descent.

For large, shuffled batches, grouping probes by entity and sorting by K
[improves locality](../benchmarks/joins.md). Results return in input order.
The scalar loop handles histories with fewer than 16,384 events. It also
runs when the iterator's lower size bound falls below either threshold
(32,768 probes total or four per indexed entity on average). These
thresholds leave eligibility unchanged.

## Timeline compiles one clock

For E = K = T, a row with known availability is eligible exactly when
`max(event_time, available_at) <= T`. Event times never change, so
[Timeline](../src/timeline.rs) sweeps these activation ticks once.
It maintains a sorted map of live ranks and records a step whenever the
winning **row** changes. An explicit null ends a match when no live rank
remains. A grouped backward as-of join on the steps then returns the same
answer at any T.

## Costs and bounds

Let N be input rows, M distinct events, U effective updates, V stored
publication roots, C winner changes, and A distinct unavailable revisions.
The lookup bounds below are per entity after an expected constant-time
hash lookup, treating key comparison and hashing as bounded cost.

| Operation | Time | Retained index space |
| --- | --- | --- |
| Build History | O(N log(N+1)) | O(M + V + U log(M+1) + A) |
| Query History | O(log(V+1) + log(M+1)) | No additional retained state |
| Build Timeline | O(N log(N+1)) | O(C + A + number of entities) |
| Query Timeline | O(log(C+1)) | No additional retained state |

Both builds also use O(N) scratch space, excluding the index. Batching Q
queries uses O(Q) extra space and can add O(Q log(Q+1)) sorting work.
Long strings increase sorting and hashing costs. The Polars adapter
materializes columns and keeps a source snapshot for gathering results.
Peak memory can far exceed the native index size. Both indexes are
immutable and live in memory. Rebuild after adding or correcting input.

The native operator accepts at most 2³²−1 source rows and at most 2³²−1
internal nodes per entity. Construction returns an error on representational
overflow. Actual memory limits may be reached much earlier. Times and
values are signed 64-bit integers, revisions are unsigned 64-bit integers.
The original Python reference accepts arbitrary-size integers.
