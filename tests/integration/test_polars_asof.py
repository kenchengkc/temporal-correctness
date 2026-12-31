import unittest
from dataclasses import replace

import polars as pl

from checks.polars_asof import polars_join
from replay import CORRECTION, at
from temporal_correctness import Revision, Timestamp, historical_join


class PolarsAdapterTests(unittest.TestCase):
    def test_both_entities_at_each_correction_cutoff(self) -> None:
        for entity in ("ABC", "XYZ"):
            for minute in (0, 5, 15):
                with self.subTest(entity=entity, minute=minute):
                    expected = historical_join(CORRECTION, entity, at(minute))
                    actual = polars_join(
                        reversed(CORRECTION),
                        entity,
                        at(minute),
                        query_dtype=pl.Enum(["XYZ", "ABC"]),
                        history_dtype=pl.Enum(["XYZ", "ABC"]),
                    )
                    self.assertEqual(actual, expected)

    def test_resolve_deletions_and_ties_before_the_asof_join(self) -> None:
        original, correction, xyz = CORRECTION
        rows = [
            replace(original, event_id="E0", event_time=at(-1)),
            replace(original, event_id="E3"),
            replace(original, event_id="E3", revision=2, available_at=at(7), deleted=True),
            correction,
            original,
            original,
            replace(xyz, event_id="E1"),
        ]
        for minute in (5, 7, 15):
            for order in (rows, rows[::-1]):
                with self.subTest(minute=minute, order=order):
                    expected = historical_join(order, "ABC", at(minute))
                    self.assertEqual(polars_join(order, "ABC", at(minute)), expected)

    def test_deletion_falls_back_to_an_older_event_or_no_match(self) -> None:
        original, correction, _ = CORRECTION
        older = Revision("ABC", "E0", 1, at(-1), at(2), None)
        deleted = replace(correction, deleted=True)
        for rows in ([], [original, deleted], [original, deleted, older]):
            with self.subTest(rows=rows):
                expected = historical_join(rows, "ABC", at(15))
                self.assertEqual(polars_join(rows, "ABC", at(15)), expected)

    def test_unknown_availability_is_audited_for_the_queried_entity_only(self) -> None:
        original, correction, xyz = CORRECTION
        rows = [
            original,
            replace(correction, available_at=None),
            replace(xyz, available_at=None),
        ]
        expected = historical_join(rows, "ABC", at(15))
        self.assertEqual(polars_join(rows, "ABC", at(15)), expected)

    def test_future_event_and_late_release(self) -> None:
        rows = [
            Revision("ABC", "E1", 1, at(4), at(9), 11),
            Revision("ABC", "E2", 1, at(10), at(1), 22),
        ]
        for minute in (5, 9, 10):
            with self.subTest(minute=minute):
                expected = historical_join(rows, "ABC", at(minute))
                self.assertEqual(polars_join(rows, "ABC", at(minute)), expected)

    def test_invalid_queries_and_history_rejected_before_joining(self) -> None:
        original, correction, _ = CORRECTION
        with self.assertRaises(TypeError):
            polars_join([], 0, at(5))  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "unit"):
            polars_join(CORRECTION, "ABC", Timestamp(0, "ms"))
        with self.assertRaisesRegex(ValueError, "conflicting"):
            polars_join([original, replace(original, available_at=at(20))], "ABC", at(5))
        with self.assertRaisesRegex(ValueError, "event time"):
            polars_join([original, replace(correction, event_time=at(1))], "ABC", at(5))

    def test_unsigned_revisions_and_payloads_are_preserved(self) -> None:
        abc, _, xyz = CORRECTION
        rows = [replace(abc, revision=2**64 - 1), replace(xyz, value=2**70)]
        for entity in ("ABC", "XYZ"):
            with self.subTest(entity=entity):
                self.assertEqual(
                    polars_join(rows, entity, at(5)), historical_join(rows, entity, at(5))
                )

    def test_streaming_returns_the_source_position_not_the_event_time(self) -> None:
        single = Revision("A", "E1", 1, Timestamp(13, "s"), Timestamp(13, "s"), 101)
        cutoff = Timestamp(17, "s")
        self.assertEqual(
            polars_join([single], "A", cutoff, engine="streaming"),
            historical_join([single], "A", cutoff),
        )
