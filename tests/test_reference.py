import unittest
from dataclasses import replace
from itertools import permutations, product

from replay import CORRECTION, at
from temporal_correctness import Match, Revision, historical_join


class HistoricalJoinTests(unittest.TestCase):
    def test_correction_cutoffs_in_every_input_order(self) -> None:
        for rows in permutations(CORRECTION):
            for minute, expected in (
                (0, None),
                (5, Match("E1", 1, 101)),
                (15, Match("E1", 2, 109)),
            ):
                with self.subTest(rows=rows, minute=minute):
                    result = historical_join(rows, "ABC", at(minute))
                    self.assertEqual(result.match, expected)

    def test_changing_unavailable_rows_together_cannot_change_the_match(self) -> None:
        original, correction, _ = CORRECTION
        deletion = Revision("ABC", "E1", 3, at(0), at(20), deleted=True)
        late = Revision("ABC", "E2", 1, at(5), at(6), 500)
        for future in product(
            (None, correction, replace(correction, value=999, available_at=at(6))),
            (None, deletion, replace(deletion, deleted=False, value=103)),
            (None, late, replace(late, event_id="E3", event_time=at(2))),
        ):
            with self.subTest(future=future):
                rows = [original, *(row for row in future if row is not None)]
                self.assertEqual(
                    historical_join(rows, "ABC", at(5)).match, Match("E1", 1, 101)
                )

    def test_another_entity_can_reuse_event_and_revision_ids(self) -> None:
        original, _, other = CORRECTION
        for xyz in (other, replace(other, event_id="E1"), replace(other, deleted=True)):
            with self.subTest(xyz=xyz):
                result = historical_join([xyz, original], "ABC", at(5))
                self.assertEqual(result.match, Match("E1", 1, 101))

    def test_future_event_already_published_waits_until_event_time(self) -> None:
        row = Revision("ABC", "E2", 1, at(5), at(1), 101)
        self.assertIsNone(historical_join([row], "ABC", at(4)).match)
        self.assertEqual(
            historical_join([row], "ABC", at(5)).match, Match("E2", 1, 101)
        )

    def test_late_arrival_beats_a_correction_to_an_older_event(self) -> None:
        original, correction, _ = CORRECTION
        late = Revision("ABC", "E0", 1, at(4), at(10), 120)
        rows = [original, late, correction]
        self.assertEqual(historical_join(rows, "ABC", at(5)).match, Match("E1", 1, 101))
        self.assertEqual(
            historical_join(rows, "ABC", at(10)).match, Match("E0", 1, 120)
        )
        self.assertEqual(
            historical_join(rows, "ABC", at(15)).match, Match("E0", 1, 120)
        )

    def test_highest_visible_revision_wins_even_if_delivered_first(self) -> None:
        original, correction, _ = CORRECTION
        rows = [correction, replace(original, available_at=at(20))]
        self.assertEqual(
            historical_join(rows, "ABC", at(20)).match, Match("E1", 2, 109)
        )

    def test_tied_events_and_revisions_with_equal_values_keep_their_identity(
        self,
    ) -> None:
        rows = [
            Revision("ABC", "E2", 2, at(0), at(1), 101),
            Revision("ABC", "E2", 1, at(0), at(0), 101),
            Revision("ABC", "E1", 3, at(0), at(2), 101),
        ]
        for order in permutations(rows):
            self.assertEqual(
                historical_join(order, "ABC", at(5)).match, Match("E2", 2, 101)
            )

    def test_visible_deletion_removes_the_event_and_exposes_the_previous_one(
        self,
    ) -> None:
        older = Revision("ABC", "E0", 1, at(0), at(1), 100)
        latest = Revision("ABC", "E1", 1, at(2), at(2), 101)
        deletion = Revision("ABC", "E1", 2, at(2), at(5), deleted=True)
        for order in permutations([older, latest, deletion]):
            self.assertEqual(
                historical_join(order, "ABC", at(4)).match, Match("E1", 1, 101)
            )
            self.assertEqual(
                historical_join(order, "ABC", at(5)).match, Match("E0", 1, 100)
            )

    def test_deleting_the_only_event_leaves_no_match_until_a_later_revision(
        self,
    ) -> None:
        original, correction, _ = CORRECTION
        deletion = replace(correction, deleted=True, value=None)
        restored = replace(correction, revision=3, available_at=at(20))
        rows = [deletion, original, restored]
        self.assertIsNone(historical_join(rows, "ABC", at(15)).match)
        self.assertEqual(
            historical_join(rows, "ABC", at(20)).match, Match("E1", 3, 109)
        )

    def test_unknown_availability_is_audited_and_cannot_hide_a_known_revision(
        self,
    ) -> None:
        original, correction, xyz = CORRECTION
        unknown = replace(correction, available_at=None, deleted=True)
        rows = [original, unknown, unknown, replace(xyz, available_at=None)]
        result = historical_join(rows, "ABC", at(15))
        self.assertEqual(result.match, Match("E1", 1, 101))
        self.assertEqual(result.unknown_availability, {("E1", 2)})
        self.assertIsNone(historical_join([unknown], "ABC", at(15)).match)

    def test_a_missing_value_is_still_a_match(self) -> None:
        row = Revision("ABC", "E1", 0, at(0), at(1), None)
        self.assertEqual(
            historical_join([row], "ABC", at(1)).match, Match("E1", 0, None)
        )

    def test_no_rows_or_no_matching_entity(self) -> None:
        self.assertIsNone(historical_join([], "ABC", at(5)).match)
        self.assertIsNone(historical_join(CORRECTION, "OTHER", at(15)).match)
