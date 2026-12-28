# How much does an embedding cache recover?

We replayed 97 date-specific questions from
[VersionQA-Legal](https://huggingface.co/datasets/VersionRAG/VersionQA-Legal/tree/6490cd770a69ddb451fed57a7cddf8ada9824f16)
on 52 dates. With a simulated one-day indexing delay, Faiss returned five
valid revisions for 96 questions. **On 25 of those 96, it missed every
member of the exact top five.**

| Indexing policy | Exact hits recovered | Pending hits | Full lists with zero overlap |
| --- | ---: | ---: | ---: |
| Immediate | 485 / 485 | 0 | 0 |
| Next day | 196 / 485 | 289 | 25 |
| Next day with text cache | 228 / 485 | 257 | 20 |

The cache reuses a vector only when identical text appeared on an earlier
date under the same encoder. This made 5,112 of 18,935 chunk revisions
ready immediately and recovered 32 hits. Same-day duplicates still wait.
The cache never reuses an older revision ID.

## When published recall stays at zero

We rebuilt a Faiss HNSW index for each date using the next-day schedule
without a cache. On 25 questions with five searchable alternatives,
every published target was pending.
For `versionqa-32`, increasing `efSearch` from 5 to 10 changed searchable
overlap from 0/5 to 5/5. Both runs returned five valid revisions.

| `efSearch` | Published hits / 485 | Searchable hits / 480 | Searchable hits on the 25 questions / 125 |
| ---: | ---: | ---: | ---: |
| 5 | 148 | 354 | 90 |
| 10 | 166 | 410 | 109 |
| 20 | 182 | 446 | 119 |
| 40 | 188 | 466 | 121 |
| 80 | 193 | 475 | 123 |
| Flat search | 196 | 480 | 125 |

One question had no searchable documents, leaving 480 searchable targets.
Search depth changes which ready vectors Faiss finds. It cannot recover
the 289 pending hits.

## What the dates mean

The [adapter](versionqa.py) takes the date in each version-specific content
question as the cutoff. A dated snapshot replaces all numbered chunk slots
in that document. A shorter version deletes its old tail. This produced 59
deletions. Edits and deletions take effect before vector readiness.

The indexing policy comparison uses MiniLM and Faiss `IndexFlatIP`.
Recall counts exact ID–revision pairs, ignoring order. On `versionqa-280`
three equal scores
changed the order without changing the set. Using only the final corpus
would return 376 revisions dated after the question.

These dates label snapshots. The delay and cache are simulations.
The study measures retrieval under these assumptions. It does not establish
publication dates, legal validity or answer quality.

## Reproduce

Use the [CPU setup](sklearn_history/README.md#reproduce-the-experiment)
through the requirements install. From the repository root, run

```sh
python -m pip install faiss-cpu==1.16.1 pyarrow==27.0.0
d=versionqa-run
python -m examples.versionqa "$d"
revision-archive build "$d/documents.jsonl" "$d/docs.ri" --dimension 384
for policy in ready cached; do
  python -m examples.sklearn_history.faiss_run "$d" --mode historical \
    --readiness "$d/$policy.jsonl" --out "$d/$policy-run.jsonl"
  revision-replay "$d/docs.ri" "$d/queries.jsonl" --archive --verify \
    --readiness "$d/$policy.jsonl" --run "$d/$policy-run.jsonl" \
    --out "$d/$policy.json" --html "$d/$policy.html"
done
```

For immediate indexing, omit `--readiness` from both commands and use new
output paths. The reports include [repair plans](../docs/diagnosis.md).
To count full lists with zero overlap, select queries with five observed
hits and no `retrieved` outcome in `as_of`.

To repeat the search-depth comparison, use the same inputs. The script
builds `IndexHNSWFlat` with inner product, M = 16, `efConstruction` = 80
and one CPU thread. Results can vary across builds.

```sh
for ef in 5 10 20 40 80; do
  python -m examples.sklearn_history.faiss_run "$d" --mode historical \
    --readiness "$d/ready.jsonl" --ef-search "$ef" --out "$d/hnsw-$ef.jsonl"
  revision-replay "$d/docs.ri" "$d/queries.jsonl" --archive \
    --readiness "$d/ready.jsonl" --run "$d/hnsw-$ef.jsonl" --out "$d/hnsw-$ef.json"
done
```

For the last column, sum `stages.searchable_overlap` where
`stages.pending_hits` and `stages.searchable_hits` both equal five.

The dataset accompanies Stuhlmann et al., [VersionRAG](https://arxiv.org/abs/2510.08109).
Questions and chunking are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Contains public sector information licensed under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
[Corpus sources](https://huggingface.co/datasets/VersionRAG/VersionQA-Legal/blob/6490cd770a69ddb451fed57a7cddf8ada9824f16/LICENSES.md).
