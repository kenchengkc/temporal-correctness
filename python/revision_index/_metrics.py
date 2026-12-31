"""Relevance and matched MLflow timings over a complete comparison stream."""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, NotRequired, TypedDict

if TYPE_CHECKING:
    from .compare import Change
    from .replay import Evidence


class Candidate(TypedDict):
    id: str
    rank: int


class Ranking(TypedDict):
    recall: float
    reciprocal_rank: float
    ndcg: float
    candidate_recall: float | None
    candidate_targets: NotRequired[list[Candidate]]


def _gain(ranks: Iterable[int]) -> float:
    return math.fsum(1 / math.log2(rank + 1) for rank in ranks)


def score_ranking(
    eligible: set[str], ranks: list[int], pool: list[Evidence] | None, k: int
) -> Ranking:
    # An empty or short response has the same ideal ranking as a full response.
    ideal = _gain(range(1, min(k, len(eligible)) + 1))
    scores = Ranking(
        recall=len(ranks) / len(eligible),
        reciprocal_rank=1 / ranks[0] if ranks else 0.0,
        ndcg=_gain(ranks) / ideal,
        candidate_recall=None,
    )
    if pool is not None:
        # Relevant documents can be absent from the vector index's exact top k.
        targets = [
            Candidate(id=hit["id"], rank=i)
            for i, hit in enumerate(pool, 1)
            if hit["status"] == "visible" and hit["id"] in eligible
        ]
        scores["candidate_targets"] = targets
        scores["candidate_recall"] = len(targets) / len(eligible)
    return scores


class Latency(TypedDict):
    queries: int
    p50: int | None
    p95: int | None
    p99: int | None


class RunMetrics(TypedDict):
    recall: float | None
    mrr: float | None
    ndcg: float | None
    candidate_recall: float | None
    latency_ns: Latency
    candidate_latency_ns: Latency


class LostLabels(TypedDict):
    documents: int
    queries: int
    same_first_rank_queries: int
    missing_from_pool: int | None
    dropped_from_pool: int | None


class Metrics(TypedDict):
    k: int
    judged_queries: int
    baseline: RunMetrics
    challenger: RunMetrics
    regressions: dict[str, int | None]
    lost_labels: LostLabels
    reranking: NotRequired[dict[str, int]]


@dataclass
class _Totals:
    recall: Decimal = Decimal(0)
    mrr: Decimal = Decimal(0)
    ndcg: Decimal = Decimal(0)
    candidate_recall: Decimal = Decimal(0)
    candidates: int = 0

    def add(self, score: Ranking) -> None:
        # Sum reported decimal scores so ties stay ties across different row orders.
        self.recall += Decimal(str(score["recall"]))
        self.mrr += Decimal(str(score["reciprocal_rank"]))
        self.ndcg += Decimal(str(score["ndcg"]))
        if score["candidate_recall"] is not None:
            self.candidate_recall += Decimal(str(score["candidate_recall"]))
            self.candidates += 1


class Measurement:
    """Keep running means and use the temporary database for exact order statistics."""

    def __init__(self, db: sqlite3.Connection, k: int):
        self.db = db
        self.k = k
        self.judged = 0
        self.baseline = _Totals()
        self.challenger = _Totals()
        self.regressions = dict(recall=0, mrr=0, ndcg=0, candidate_recall=0)
        self.lost = self.affected = self.same_rank = self.dropped = 0
        self.reranking: dict[str, int] = {}
        db.execute("PRAGMA cache_size=-2048")
        db.execute("CREATE TABLE timings (series TEXT, ns INTEGER)")

    def observe(self, rows: Iterable[Change]) -> Iterator[Change]:
        for row in rows:
            a, b = row["baseline"], row["challenger"]
            if "reranking" in row:
                for kind, ids in row["reranking"].items():
                    self.reranking[kind] = self.reranking.get(kind, 0) + len(ids)
            for role in ("span", "candidate_span"):
                if role in a and role in b:
                    self.db.executemany(
                        "INSERT INTO timings VALUES (?,?)",
                        (
                            ("baseline_" + role, int(a[role]["duration_ns"])),
                            ("challenger_" + role, int(b[role]["duration_ns"])),
                        ),
                    )
            if row["eligible"]:
                self.judged += 1
                left, right = a["metrics"], b["metrics"]
                self.baseline.add(left)
                self.challenger.add(right)
                if lost := row["lost_labels"]:
                    self.lost += len(lost)
                    self.affected += 1
                    self.same_rank += a["target_rank"] == b["target_rank"]
                    if "candidate_targets" in right:
                        pool = {hit["id"] for hit in right["candidate_targets"]}
                        self.dropped += len(pool.intersection(lost))
                self.regressions["recall"] += right["recall"] < left["recall"]
                self.regressions["mrr"] += right["reciprocal_rank"] < left["reciprocal_rank"]
                self.regressions["ndcg"] += right["ndcg"] < left["ndcg"]
                before, after = left["candidate_recall"], right["candidate_recall"]
                if before is not None and after is not None:
                    self.regressions["candidate_recall"] += after < before
            yield row

    def _latency(self, series: str) -> Latency:
        (n,) = self.db.execute(
            "SELECT COUNT(*) FROM timings WHERE series=?", (series,)
        ).fetchone()

        def percentile(p: int) -> int | None:
            if not n:
                return None
            # Zero-based offset for nearest rank ceil(n * p / 100).
            (ns,) = self.db.execute(
                "SELECT ns FROM timings WHERE series=? ORDER BY ns LIMIT 1 OFFSET ?",
                (series, (n * p - 1) // 100),
            ).fetchone()
            return int(ns)

        return Latency(queries=n, p50=percentile(50), p95=percentile(95), p99=percentile(99))

    def _run(self, totals: _Totals, name: str) -> RunMetrics:
        n = self.judged
        return RunMetrics(
            recall=float(totals.recall / n) if n else None,
            mrr=float(totals.mrr / n) if n else None,
            ndcg=float(totals.ndcg / n) if n else None,
            candidate_recall=(
                float(totals.candidate_recall / n) if n and totals.candidates == n else None
            ),
            latency_ns=self._latency(name + "_span"),
            candidate_latency_ns=self._latency(name + "_candidate_span"),
        )

    def summary(self) -> Metrics:
        self.db.execute("CREATE INDEX by_duration ON timings (series, ns)")
        baseline = self._run(self.baseline, "baseline")
        challenger = self._run(self.challenger, "challenger")
        regressions: dict[str, int | None] = dict(self.regressions)
        if baseline["candidate_recall"] is None or challenger["candidate_recall"] is None:
            regressions["candidate_recall"] = None
        logged = challenger["candidate_recall"] is not None
        report = Metrics(
            k=self.k,
            judged_queries=self.judged,
            baseline=baseline,
            challenger=challenger,
            regressions=regressions,
            lost_labels=LostLabels(
                documents=self.lost,
                queries=self.affected,
                same_first_rank_queries=self.same_rank,
                missing_from_pool=self.lost - self.dropped if logged else None,
                dropped_from_pool=self.dropped if logged else None,
            ),
        )
        if self.reranking:
            report["reranking"] = self.reranking
        return report
