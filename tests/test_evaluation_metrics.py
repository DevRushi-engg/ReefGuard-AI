import unittest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.evaluate_model import compute_binary_metrics


class EvaluationMetricsTests(unittest.TestCase):
    def test_confusion_matrix_precision_recall_f1(self) -> None:
        # 10 CORAL->CORAL, 0 CORAL->CORAL_BL, 2 CORAL_BL->CORAL, 8 CORAL_BL->CORAL_BL
        records = (
            [{"expected_label": "CORAL", "predicted_label": "CORAL"}] * 10
            + [{"expected_label": "CORAL_BL", "predicted_label": "CORAL"}] * 2
            + [{"expected_label": "CORAL_BL", "predicted_label": "CORAL_BL"}] * 8
        )
        res = compute_binary_metrics(records)
        self.assertEqual(res["sample_accuracy"], 0.9000)
        self.assertEqual(res["metrics"]["CORAL"]["precision"], 0.8333)
        self.assertEqual(res["metrics"]["CORAL"]["recall"], 1.0000)
        self.assertEqual(res["metrics"]["CORAL"]["f1_score"], 0.9091)
        self.assertEqual(res["metrics"]["CORAL_BL"]["precision"], 1.0000)
        self.assertEqual(res["metrics"]["CORAL_BL"]["recall"], 0.8000)
        self.assertEqual(res["metrics"]["CORAL_BL"]["f1_score"], 0.8889)
        self.assertEqual(res["metrics"]["macro_avg"]["precision"], 0.9167)
        self.assertEqual(res["metrics"]["macro_avg"]["recall"], 0.9000)
        self.assertEqual(res["metrics"]["macro_avg"]["f1_score"], 0.8990)


if __name__ == "__main__":
    unittest.main()
