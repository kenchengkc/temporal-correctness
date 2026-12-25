import unittest
from dataclasses import replace

from temporal_correctness import Match, Revision, Timestamp, historical_join

T = Timestamp(10, "s")
ROW = Revision("ABC", "E1", 1, T, T, 101)


class ValidationTests(unittest.TestCase):
    def test_exact_duplicate_is_idempotent(self) -> None:
        result = historical_join(iter([ROW, replace(ROW)]), "ABC", T)
        self.assertEqual(result.match, Match("E1", 1, 101))

    def test_conflicting_duplicates_are_invalid_even_outside_the_cutoff(self) -> None:
        for conflict in (
            replace(ROW, value=102),
            replace(ROW, available_at=Timestamp(11, "s")),
            replace(ROW, deleted=True),
        ):
            with (
                self.subTest(conflict=conflict),
                self.assertRaisesRegex(ValueError, "E1"),
            ):
                historical_join([ROW, conflict], "ABC", T)

    def test_event_time_is_immutable_across_revisions(self) -> None:
        changed = replace(ROW, revision=2, event_time=Timestamp(8, "s"))
        with self.assertRaisesRegex(ValueError, "E1"):
            historical_join([changed, ROW], "ABC", T)

    def test_same_integer_ticks_in_different_units_are_incompatible(self) -> None:
        ms = Timestamp(10, "ms")
        with self.assertRaisesRegex(ValueError, "unit"):
            historical_join([ROW], "ABC", ms)
        with self.assertRaisesRegex(ValueError, "unit"):
            historical_join([replace(ROW, available_at=ms)], "ABC", T)
        with self.assertRaisesRegex(ValueError, "unit"):
            historical_join(
                [ROW, replace(ROW, entity="XYZ", event_time=ms, available_at=ms)],
                "ABC",
                T,
            )

    def test_normalized_milliseconds_work(self) -> None:
        ms = Timestamp(10_000, "ms")
        row = replace(ROW, event_time=ms, available_at=ms)
        self.assertEqual(historical_join([row], "ABC", ms).match, Match("E1", 1, 101))

    def test_times_require_labeled_integer_ticks(self) -> None:
        with self.assertRaises(ValueError):
            Timestamp(10, "minutes")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Timestamp(True, "s")
        with self.assertRaises(TypeError):
            Timestamp(1.5, "s")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            historical_join([], "ABC", 10)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            replace(ROW, event_time=10)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            replace(ROW, available_at=10)  # type: ignore[arg-type]

    def test_group_keys_must_be_strings_on_both_sides(self) -> None:
        with self.assertRaises(TypeError):
            historical_join([ROW], 0, T)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            replace(ROW, entity=0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            replace(ROW, event_id=None)  # type: ignore[arg-type]

    def test_booleans_cannot_alias_integer_fields(self) -> None:
        with self.assertRaises(TypeError):
            replace(ROW, revision=True)
        with self.assertRaises(TypeError):
            replace(ROW, value=False)
        with self.assertRaises(TypeError):
            replace(ROW, deleted=1)  # type: ignore[arg-type]

    def test_ids_cannot_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            historical_join([], "", T)
        with self.assertRaises(ValueError):
            replace(ROW, entity="")
        with self.assertRaises(ValueError):
            replace(ROW, event_id="")

    def test_negative_revision_is_invalid(self) -> None:
        with self.assertRaises(ValueError):
            replace(ROW, revision=-1)
