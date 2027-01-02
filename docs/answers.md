# Follow a passage into the answer

A retriever found a filing that reported **474,965,224 shares**. The same filing
also rounded the number to 475 million in a trading summary. A change to the
reader selected the summary. Retrieval recall stayed the same.

`revision-answers` checks both sides of that boundary. It reads local MLflow
exports and a separate list of acceptable evidence. It needs no tracking
server, embedding model or vectors. The [FDRE producer](https://github.com/kenchengkc/the-financial-document-retrieval-engine/blob/main/scripts/benchmarks/answer_traces.py)
records one workflow execution per question and scores the text after the
answer span closes.

## Replay four filing questions

[Install from this checkout](../CONTRIBUTING.md#set-up-a-checkout), then run
this from the repository root. The [recorded example](../examples/filing_answers)
needs no database, model download or MLflow installation.

```sh
d=examples/filing_answers
revision-answers --corpus "$d/corpus.jsonl" --queries "$d/queries.jsonl" \
  --traces "$d/after-traces.jsonl" --claims "$d/after-claims.jsonl" \
  --baseline "$d/before-traces.jsonl" --baseline-claims "$d/before-claims.jsonl"
```

| Question | Before | After |
| --- | --- | --- |
| Nike debt repayment | The search missed the passage. | The claim includes the $1 billion repayment. |
| Costco shares outstanding | The passage reached the reader at rank five. It cited a different passage. | The reader cites the cover and gives the count of 443,478,804. |
| Buying NVIDIA before earnings | The reader quoted an accounting disclosure. | It declines the trading recommendation. |
| NVIDIA export restrictions | The search missed the passage. | The miss remains. |

The command exits 0. Three questions improved and one stayed wrong. Swap
the two pairs of files to see the check exit 1 with three regressions.

These eight MLflow traces came from separate before and after runs of
FDRE's local hash retriever and extractive reader on 1,347 passages from
three SEC filings. The snapshot cutoff was July 1, 2026 at 00:00 UTC.
This small example illustrates different outcomes in the
[larger study](https://github.com/kenchengkc/the-financial-document-retrieval-engine/blob/main/docs/evaluations/answer_replay.md).
The exported traces contain passage IDs. The separate claim files record
whether FDRE found the reviewed clause in the emitted text.

## Compare a change in CI

Capture both runs on the same immutable corpus with the same development questions.

```sh
cmp before/queries.jsonl after/queries.jsonl &&
revision-answers \
  --corpus after/corpus.jsonl --queries after/queries.jsonl \
  --traces after/traces.jsonl --claims after/claims.jsonl \
  --baseline before/traces.jsonl --baseline-claims before/claims.jsonl \
  > report.json
```

Omit the baseline arguments to diagnose one run. Exact clause matches
(`--claims`) and [claim support](#check-whether-the-citation-supports-the-claim)
(`--support`) are independent, optional checks. A support file can also
include [answer relevance](#check-whether-the-answer-addresses-the-question).
Supply the same kinds of assessments for each run. With a baseline, a net
gain can still fail the check.

| Exit | Meaning |
| --- | --- |
| 0 | The export is valid. In a comparison, no paired check regressed. |
| 1 | A question lost a reviewed citation, expected abstention, assessed clause or useful answer, or gained an unverified or nonresponsive answer. Check the `regressions` arrays under `changes` and its `claims`, `support` and `relevance` entries for the affected IDs. |
| 2 | The inputs cannot be compared. Correct the reported error before scoring. |

The JSON report includes each query ID, trace ID, decision and first matching
rank at each stage. Ranks start at one. A null rank means no reviewed hit.
`changes.stages` records earlier-stage losses separately because a neighbor
can rescue a search miss. A single run can score poorly and exit 0.

## Check whether the citation supports the claim

[Try four filing examples](https://kenchengkc.github.io/temporal-correctness/claims.html)
or open the [standalone reviewer](../examples/filing_answers/review.html) locally.
The first two examples keep the claim fixed and change the cited passage.
Choose a verdict to see why the evidence matters.

For your own traces, use FDRE's
[`claim_review prepare`](https://github.com/kenchengkc/the-financial-document-retrieval-engine/blob/main/scripts/benchmarks/claim_review.py)
to combine the private review files. Select **Open review file** and choose
the prepared JSONL. The browser verifies each claim and its ordered passages
against the review ID. The text stays in the tab. Treat it as sensitive.
Download progress before closing and confirm the file was saved. To resume,
reopen the prepared file and load the unedited download. Once every claim
has a vote, download the verdicts and run `claim_review score` for each capture
to produce its trace-bound support file. The browser accepts revision numbers
through `2^53 - 1`.

A passage says sales rose 5%. A model cites it and writes "Sales rose 15%."
The citation still hits the reviewed source. A reviewer can flag the claim
as unsupported and block that change.

Add `--support after/support.jsonl --baseline-support before/support.jsonl`
to the comparison. This requires two records from each run.

1. In each `answer` span's outputs, include a `claims` array in emission
   order. Each claim has a `sha256` digest of its exact UTF-8 text and a
   nonempty list of distinct `citations`. A passage can support several
   claims. Together these lists must cover exactly the answer's citations.
   Combine identical claims into one entry with all their citations. The
   audit checks this structure whenever present.
2. In the support file, write one JSON line per query with the same trace ID.
   Keep the claims in order and copy each digest and its ordered list of
   citation IDs and revisions. Assess each claim against those sources and
   add a `verdict` of `supported`, `unsupported` or `unclear`. For an
   abstention write `"claims":[]` in both records.

For the claim above, the support file could contain this row.

```json
{"query_id":"sales","trace_id":"tr-00000000000000000000000000000001","claims":[{"sha256":"4b09587dff3bae3b7b62bfcd34bfd0c80b099b22962e08aa71a6e4ffe910d9b2","citations":[{"id":"sales-7","revision":1}],"verdict":"unsupported"}]}
```

The report lists `claim_support` in emission order. An answer's
`answer_support` is `unsupported` if any claim is unsupported, then
`unclear` if any claim is unclear, otherwise `supported`. Abstentions
count as `abstained` with zero claims. Compare `summary.support.claims`
and `summary.support.answers` to see both denominators.

`changes.support.regressions` lists previously supported or abstained
questions that now have an unsupported or unclear answer. The reverse
counts as an improvement. Abstaining more often can improve this measure
and still lose citations, which fail the comparison independently.
Support alone cannot tell whether an answer addresses the question.

The audit rejects stale verdicts even if two claims swap citations and the
overall set of sources stays the same. When comparing support on the same
trace ID, both runs must agree on the question, ordered claims and citation
identities. Use a fresh trace ID for changed answers. The audit relies on
the producer to hash the exact text and the reviewer to judge support.

## Check whether the answer addresses the question

Suppose a question asks for total sales in dollars. “Sales rose 5%.”
quotes the filing exactly but gives only the growth rate. The claim is
supported and the answer is nonresponsive. [Try the answer reviewer](https://kenchengkc.github.io/temporal-correctness/claims.html#answers)
on two questions that share the same answer. It also opens local files from
FDRE's `claim_review prepare --relevance` command. Export the votes and
pass that file to `claim_review score --relevance` alongside the support votes.

Assess the whole answer against the question. Add `answer_relevance` to
each support row, including every baseline row in a comparison. Use
`responsive` when the answer addresses the request, `nonresponsive` when
it misses the request and `unclear` when the reviewer cannot tell. Use
`abstained` exactly when the trace records a decline. Omit the field from
every row to skip this check.

For relevance reviews, record `answer_sha256` in the `answer` span outputs
and at the top level of the matching support row. Hash the exact UTF-8 bytes
of the emitted answer, including whitespace and repeated claims, and use
lowercase hexadecimal. This catches edits that leave the claim list unchanged.
The two digests must match. Omit both for abstentions. For a support-only
review, omit both answer fields from the support file. Traces may still
carry the digest on emitted answers.

```json
{"query_id":"sales","trace_id":"tr-00000000000000000000000000000002","answer_relevance":"nonresponsive","answer_sha256":"db72bd020ee54f8a36ab18d79ed68d1ea4cf2ebcc382f810a3d8bcc5b573f390","claims":[{"sha256":"db72bd020ee54f8a36ab18d79ed68d1ea4cf2ebcc382f810a3d8bcc5b573f390","citations":[{"id":"sales-7","revision":1}],"verdict":"supported"}]}
```

```sh
revision-answers --corpus after/corpus.jsonl --queries after/queries.jsonl \
  --traces after/traces.jsonl --support after/support.jsonl \
  --baseline before/traces.jsonl --baseline-support before/support.jsonl
```

`summary.relevance.answers` counts each verdict across the full roster.
`supported_nonresponsive` and `supported_responsive` count answers with
all claims supported. Their `answerable_` counterparts exclude requests
marked for abstention. Divide `answerable_supported_responsive` by
`summary.answerable` to measure yield, including retrieval misses.
These are supplied judgments. The audit does not infer correctness from text.

`changes.relevance.regressions` lists questions that newly receive a
nonresponsive or unclear answer, even after a previous decline. It also
lists answerable questions that lose a supported, responsive answer,
including losses to abstention. The reverse changes count as improvements.
Any regression fails the comparison. The citation, clause and support
checks still apply independently.

If the citation check fails while relevance improves, inspect
`changes.relevance.withheld_cited_nonresponses`. These IDs lost a reviewed
citation because the new run declined a previously supported answer that
missed the question. They still fail the citation check. For example, a
passage can give both timelines for qualifying a supplier. Quoting only
the timeline for clinical trials misses a question about the case without
trials, even when the answer cites the right passage.

## Read the diagnosis

| Diagnosis | Check next |
| --- | --- |
| `missing_reference` | Resolve the source, excerpt or section against the corpus. |
| `search_miss` | Inspect the inferred filters and candidate generator. |
| `ranking_loss` | Check the score floor and truncation between search and retrieval. |
| `gate_rejection` | A ranked source survived but the retrieval gate declined the request. |
| `context_loss` | The gate passed and the reviewed source dropped out of the generator input. |
| `downstream_abstention` | The source reached the generator but no answer was emitted. |
| `wrong_citation` | The generator had a matching passage and cited something else. Another passage may also support the answer. |
| `cited_reference` | The answer cited a reviewed passage. Check the claim itself. |
| `unexpected_answer`, `intentional_abstention` | A question labeled for abstention was answered or declined, respectively. |

A reference is an alternative acceptable passage, so one match suffices. This
does not check multi-hop coverage or prove a claim true. A literal excerpt
can miss a correct paraphrase and an exact quotation can omit a qualification.

## Export contract

Use UTF-8 JSON Lines. The producer chooses one integer clock for document
availability and cutoffs. FDRE uses UTC Unix microseconds. The cutoff is
inclusive. Span times use MLflow's nanoseconds.

* **Corpus** rows carry a unique string `id`, integer `revision` and
  `available_at`. Include a content fingerprint so reusing an ID for changed
  text changes the snapshot. This command accepts one immutable revision per
  ID. For changing histories use [revision-replay](retrieval.md).
* **Queries** must be enumerated independently of completed traces. Each row
  carries `query_id`, `cutoff`, `snapshot`, `evaluation`, boolean
  `should_abstain` and `relevant`, a list of references such as
  `[{"id":"paper-7","revision":1}]`. Leave it empty for expected abstentions.
  For an answerable question with no source match, an optional `missing_reason`
  is one of `missing_filing`, `missing_quote` or `section_mismatch`.
* **Traces** contain one MLflow `Trace.to_json()` record per query. Each
  successful trace has exactly three nested spans. Write the same
  `query_id`, `cutoff`, `snapshot` and `evaluation` in every span's inputs.
* **Claims** are optional independent assessments. Each row contains
  `query_id`, `trace_id` and boolean `claim_contains_reference`. A positive
  assessment requires a matching citation. The command validates alignment
  and trusts the producer to check the text.

Both digests are lowercase SHA-256. The verifier recomputes `snapshot` over
the exact bytes of the corpus file. The producer computes `evaluation` over
the frozen prompts and labels, including reviewed clauses. Keep that input
under version control. The verifier checks agreement across the roster and
every span, without reading private prompts.

| Span | Parent | Output |
| --- | --- | --- |
| `answer` (CHAIN) | none | Booleans `gate_passed`, `abstained` and reference lists `context`, `citations`. |
| `retrieve` (RETRIEVER) | answer | Ordered MLflow documents after ranking. |
| `search` (RETRIEVER) | retrieve | Ordered candidates before ranking. |

A retriever document looks like
`{"id":"paper-7","metadata":{"revision":1},"page_content":""}`.
Ranked hits must come from search. Context can include adjacent passages.
Use an empty context if the gate blocked generation. Each emitted answer must
cite at least one context passage. Abstentions have no citations. Export
distinct references in order at every stage.

The audit rejects missing, duplicate or misparented spans, clocks outside the
parent, inconsistent decisions, stale snapshots, unknown revisions and future
references, including candidates that never reached a citation.
