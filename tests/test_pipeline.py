from __future__ import annotations

from pathlib import Path
import unittest

from src.pipeline import run_pipeline


class AnomalyDetectionPipelineTestCase(unittest.TestCase):
    def test_pipeline_contract(self) -> None:
        result = run_pipeline(Path(__file__).resolve().parents[1])
        self.assertIn("selected_model", result)
        self.assertIn("candidate_results", result)
        self.assertGreater(result["dataset_rows"], 100)
        self.assertGreater(result["candidate_results"][result["selected_model"]]["average_precision"], 0.5)


if __name__ == "__main__":
    unittest.main()
