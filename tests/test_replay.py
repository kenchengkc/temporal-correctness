import subprocess
import sys
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "replay.py"


class ReplayTests(unittest.TestCase):
    def test_replay_checks_all_three_cutoffs(self) -> None:
        run = subprocess.run([sys.executable, SCRIPT], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("16:00", run.stdout)
        self.assertIn("16:05", run.stdout)
        self.assertIn("16:15", run.stdout)

    def test_ignoring_availability_exposes_both_leaks_without_xyz(self) -> None:
        run = subprocess.run(
            [sys.executable, SCRIPT, "--event-time-only"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(run.returncode, 1, run.stderr)
        self.assertRegex(run.stdout, r"16:00.*no match.*E1.*109")
        self.assertRegex(run.stdout, r"16:05.*E1.*101.*E1.*109")
        self.assertEqual(run.stdout.count("1 row"), 1)
        self.assertEqual(run.stdout.count("2 rows"), 1)
        self.assertNotIn("XYZ", run.stdout)
