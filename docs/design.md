# How the indexes work

Let a probe be an entity, an event cutoff **E**, and a knowledge cutoff **K**.
The operator returns one original row position or no match. A useful example
is “Find the latest quarter ending by March 31 using releases published by
September 25.” Backtests typically set E = K. Reconstructing how one quarter
was revised requires varying K independently.

## Semantics before optimization

1. Keep the requested entity, event time ≤ E, known availability ≤ K. A missing
   availability excludes the revision and is auditable separately.
2. For each event keep the largest logical revision among those rows, even if
   it arrived first. An exact duplicate resolves to the first input position.
3. Discard winning tombstones. The largest remaining (event time, event ID)
   wins. A null payload is a legitimate match.

A deletion suppresses the entire event until a higher revision restores it.
If event B is deleted, an older event A can become the answer again.
Filtering out deletions before step 2 would expose a stale B. Selecting the
latest arrival instead of the highest visible revision would let a delayed
old copy overwrite a correction.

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

Updates are ordered by their activation tick, then by rank, then by decreasing
revision. The compiler remembers the greatest revision seen for each rank.
An equal or smaller revision can never win at this or any later tick, so it
is safe to drop. A tombstone must advance this maximum even if the event is
already absent. Updates at the same tick are published atomically.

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

**Why lookup works.** After every batch, each leaf is either the highest
visible live revision of that event or empty. This holds initially for the
empty tree. The compiler emits only winning updates and path copying replaces
exactly their leaves, establishing the invariant for the next root. Binary
search for the last root at or before K therefore implements visibility at
K. The event-time prefix implements E because the event time is immutable.
Searching the right child first returns the greatest live rank in the prefix.
When a partially covered right subtree fails, the first nonempty fully
covered left subtree guarantees a hit. Only one boundary path and one
successful descent are necessary.

For large batches, grouping probes by entity and sorting them by K improves
locality on shuffled workloads. Results scatter back into their original
positions. The implementation uses a scalar loop for batches smaller than
32,768, histories with fewer than 16,384 events, or fewer than four probes
per indexed entity on average. These are heuristics. They do not affect
which row is eligible. See [measurements](../benchmarks/README.md).

## Timeline compiles one clock

For E = K = T, a row is eligible exactly when
`max(event_time, available_at) <= T`. With immutable event times, a single
sweep over those activation ticks suffices. [Timeline](../src/timeline.rs)
maintains a sorted map of live ranks, recording a step only when its maximum
winning **row** changes. A transition to no match records an explicit null.
The previous winner cannot carry through a deletion. A grouped backward
as-of join on these steps now implements the original one-clock operator.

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
Long strings increase sorting and hashing costs. The Python adapter
materializes columns and stores an independent source snapshot for
gathering results. Its peak memory can exceed the native index by a large
factor. The current implementation is in-memory, immutable, and optimized
for repeated queries. Rebuild after adding or correcting input.

The native operator accepts at most 2³²−1 source rows and at most 2³²−1
internal nodes per entity. Construction returns an error on representational
overflow. Actual memory limits may be reached much earlier. Times and
values are signed 64-bit integers, revisions are unsigned 64-bit integers.
The original Python reference accepts arbitrary-size integers.
