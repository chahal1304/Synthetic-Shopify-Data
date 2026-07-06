from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from generate import build_phase5
from outputs import export_phase6_outputs, validate_phase6_outputs


def _has_parquet_engine() -> bool:
    try:
        import pyarrow  # noqa: F401

        return True
    except ImportError:
        try:
            import fastparquet  # noqa: F401

            return True
        except ImportError:
            return False


class Phase6OutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.phase5 = build_phase5()

    def test_causal_order_id_is_nullable_for_non_conversions(self) -> None:
        non_conversions = [
            record for record in self.phase5.causal_ground_truth if record.observed_outcome == 0
        ]
        conversions = [
            record for record in self.phase5.causal_ground_truth if record.observed_outcome == 1
        ]
        self.assertGreater(len(non_conversions), 0)
        self.assertGreater(len(conversions), 0)
        self.assertTrue(all(record.order_id is None for record in non_conversions))
        self.assertTrue(all(record.order_id is not None for record in conversions))

    @unittest.skipUnless(_has_parquet_engine(), "Parquet engine not installed")
    def test_phase6_outputs_validate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = export_phase6_outputs(self.phase5, Path(tmpdir) / "out")
            self.assertEqual(validate_phase6_outputs(self.phase5, manifest), [])
            self.assertGreater(len(manifest["exported_files"]), 0)
            self.assertEqual(
                manifest["causal_ground_truth_rows"],
                len(self.phase5.causal_ground_truth),
            )


if __name__ == "__main__":
    unittest.main()
