# Exact retrieval from changing corpora

[VectorIndex](../src/retrieval.rs) returns up to **k** rows with the
highest dot products among revisions visible at a given tick.

## Why filtering the output fails

With query `[1]`, each one-dimensional vector scores its own value.
Revision numbers are local to each document.

| Document | Revision | Available at | Score | Ticks when searchable |
| --- | ---: | ---: | ---: | --- |
| A | 1 | 0 | 2 | 0 through 3 |
| A | 2 | 5 | 100 | Never |
| A | 3 | 4 | Deleted | Never |
| A | 4 | 8 | 7 | 8 onward |
| B | 1 | 0 | −2 | 0 onward |

At tick 5 only B is live. Searching all revisions first ranks A revision 2
highest. A publication-time filter keeps this deleted document. For k = 1
a status check drops it, leaving no result. Even a larger fixed
candidate pool can fail because any number of superseded rows can outrank B.

## Visibility windows

For an ID, keep the largest revision number released by the cutoff, even
when it deletes the document. A higher live revision can restore the ID.
Rows of unknown availability never enter the snapshot. All rows must have
nonempty IDs and unique (ID, revision) pairs. Every supplied vector must be
finite and match the declared positive dimension.

Sort each ID's rows by descending revision. Before processing a row, the
running minimum release tick is the first time **any** higher revision
becomes available. Call this bound `end`. A live row released at `start`
can win exactly on `[start, end)`. Skip empty windows. Include tombstones
in the running minimum so delayed older copies cannot resurrect a document.
Equal-time releases therefore resolve atomically to the highest revision.

The implementation stores the inclusive last tick of each nonempty window.
The subtraction `end - 1` is safe because `end > start`. With no upper
bound the window includes `i64::MAX`. No tick is reserved as a sentinel.

## Finding every active vector exactly once

A centered interval tree indexes the windows. Each node chooses the median
start as its center and retains the windows containing it. The children
receive windows wholly to the left or right. Even when many starts coincide,
neither child receives more than half the parent's input.

Two endpoint lists refer to one copy of each retained vector.

- Before the center, all retained windows end after the cutoff. Read the
  ascending start list until the first start beyond the cutoff, then go left.
- After the center, all retained windows have begun. Read the descending
  last-tick list until the first expired window, then go right.
- At the center, take the whole node and stop.

Only one child can contain the query tick. Each reported window belongs to
one node, and windows of a single ID never overlap. The traversal scores
exactly one vector per live ID, with at most one failed endpoint check per
visited node. The visit order does not affect rankings.

## Ranking and cost

The inner product widens both `f32` operands to `f64` before multiplying
and sums products in coordinate order. BLAS implementations using a
different order or lower precision can resolve near ties differently.
For cosine similarity, normalize nonzero document vectors before indexing
and nonzero queries before searching.

A bounded heap keeps the worst retained result at its root. Once full,
it replaces that result only when a better candidate arrives. By induction
the heap holds the best **k** results so far. Scores sort high to low.
Ties use ascending UTF-8 document ID, encoded as a dense lexical rank at
build time. Row numbers refer to the caller's original input order.

With a readiness log, `search_with_readiness` scores each visible row
once and sends it to one of two heaps, ready or pending. Each keeps at
most k rows. The ready heap gives the searchable ranking. The best k
rows in the union give the published ranking. Any discarded row already
lost to k rows in its own heap. Both heaps use the same tie order.

The Rust API takes one optional tick per input row. `None` means pending
throughout. The [archive scanner](../src/scan.rs) takes one tick per
window in the current block. Visibility is resolved before either check,
so a pending edit still hides its predecessor.

For the Rust index, let N be archive rows, V retained live windows,
D vector width, A documents visible at the cutoff and H = min(k, A).
Assume bounded ID comparison cost.

| Operation | Cost |
| --- | --- |
| Build | O(N log(N+1) + ND) time |
| Retained index | O(V(D+1)) space, with VD floats and 2V endpoint postings |
| Count live IDs | O(log(V+1) + A) time without reading vectors |
| Search, k > 0 | O(D + log(V+1) + A(D + log(H+1))) time and O(H) result storage |
| Search, k = 0 | O(D) time to validate the query |

The [CPU benchmark](../benchmarks/retrieval.md) varies history depth at
fixed snapshot sizes. Search skips superseded revisions and scores every
live document once. Use this immutable index for repeated historical
queries or to check approximate search. Rebuild it when the archive changes.

The Python wrapper also keeps metadata for every input row. Replaying a
corpus cannot establish when the embedding model was trained or whether
a downstream model already knows the answer.

## Check the implementation

Run `cargo test --locked --release --test retrieval`. The [Rust
tests](../tests/retrieval.rs) compare the tree against a fresh ordered map
of highest visible revisions and a stable full sort. One check enumerates
all 7⁵ assignments of five revision slots across two IDs. Each slot is
unknown, or live or deleted at one of three ticks. Five cutoffs and four
values of k exercise every assignment. Other tests cover shuffled histories,
concurrent readers, subnormal products, input validation and both signed
timestamp limits.
