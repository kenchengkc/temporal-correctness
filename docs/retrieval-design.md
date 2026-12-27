# Exact retrieval from changing corpora

[VectorIndex](../src/retrieval.rs) answers a replay question. Given the
embeddings and publication history of every document, which **k** rows
would a dot-product retriever have returned at a specific tick?

## Why filtering the output fails

Suppose the query is `[1]`. Scores below are the first coordinates of
one-dimensional vectors. The revision numbers are local to each document.

| Document | Revision | Available at | Score | Ticks when searchable |
| --- | ---: | ---: | ---: | --- |
| A | 1 | 0 | 2 | 0 through 3 |
| A | 2 | 5 | 100 | Never |
| A | 3 | 4 | Deleted | Never |
| A | 4 | 8 | 7 | 8 onward |
| B | 1 | 0 | −2 | 0 onward |

At tick 5 the only answer is B. A retriever that searches the archive
first returns A revision 2 as its top hit. Filtering that hit by publication
time keeps a deleted document. Checking revision status drops the hit but
leaves the result empty. A larger fixed candidate pool can fail too. Any
number of superseded documents can outrank B.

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

Compute the raw inner product by widening both `f32` operands to `f64`
before multiplication and accumulating in coordinate order. This preserves
a specific floating-point reduction order. A BLAS library using a different
order or lower precision can resolve near ties differently. For cosine
similarity, normalize nonzero query and document vectors before indexing
and searching.

A bounded heap keeps the worst retained result at its root. Replace that
result only when a better candidate arrives. By induction the heap holds
the best **k** results so far. Scores sort high to low. Equal scores use
ascending UTF-8 document ID, encoded as a dense lexical rank at build time.
Returned row numbers refer to the caller's original input order.

Let N be archive rows, V retained live windows, D vector width, A documents
visible at the cutoff and H = min(k, A). Assume bounded ID comparison cost.

| Operation | Cost |
| --- | --- |
| Build | O(N log(N+1) + ND) time |
| Retained index | O(V(D+1)) space, with VD floats and 2V endpoint postings |
| Count live IDs | O(log(V+1) + A) time without reading vectors |
| Search, k > 0 | O(D + log(V+1) + A(D + log(H+1))) time and O(H) result storage |
| Search, k = 0 | O(D) time to validate the query |

The [CPU benchmark](../benchmarks/retrieval.md) varies history depth at
fixed snapshot sizes. The tree skips scoring old revisions. Every visible
document still costs a dot product. The immutable index suits repeated
historical queries and evaluation of approximate search systems. Rebuild
it when the archive changes. Replaying a corpus alone cannot establish
when the embedding model was trained or whether a downstream model already
knows the answer.

## Check the implementation

Run `cargo test --locked --release --test retrieval`. The [Rust
tests](../tests/retrieval.rs) compare the tree against a fresh ordered map
of highest visible revisions and a stable full sort. One check enumerates
all 7⁵ assignments of five revision slots across two IDs. Each slot is
unknown, or live or deleted at one of three ticks. Five cutoffs and four
values of k exercise every assignment. Other tests cover shuffled histories,
concurrent readers, subnormal products, input validation and both signed
timestamp limits.
