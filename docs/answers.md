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

Omit both baseline arguments to diagnose one run. Omit both claims files
when only passage-level judgments are available. With a baseline, a net gain
can still fail the check.

| Exit | Meaning |
| --- | --- |
| 0 | The export is valid. In a comparison, no previously passing question lost a reviewed citation, expected abstention or assessed clause. |
| 1 | A paired regression occurred. Read `changes.regressions` and `changes.claims.regressions` for the affected IDs. |
| 2 | The inputs cannot be compared. Correct the reported error before scoring. |

The JSON report includes each query ID, trace ID, decision and first matching
rank at each stage. Ranks start at one. A null rank means no reviewed hit.
`changes.stages` records earlier-stage losses separately because a neighbor
can rescue a search miss. A single run can score poorly and exit 0.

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
