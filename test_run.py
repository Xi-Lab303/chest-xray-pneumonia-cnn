"""Small, data-free checks for evaluation and exact-pixel overlap handling."""
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from run import evaluate, index_images, select_threshold


class EvaluationTest(unittest.TestCase):
    def test_confusion_matrix_orientation(self):
        m = evaluate([0, 0, 0, 1, 1], [.8, .2, .4, .4, .7], .5)
        self.assertEqual([m[k] for k in ("TN", "FP", "FN", "TP")], [2, 1, 1, 1])
        self.assertAlmostEqual(m["sensitivity"], .5)
        self.assertAlmostEqual(m["specificity"], 2 / 3)

    def test_validation_selection_can_fail(self):
        self.assertIsNone(select_threshold([0, 1], [.1, .2]))
        self.assertIsNone(select_threshold([0, 1], [.99, .99]))
        self.assertEqual(select_threshold([0, 1], [.2, .7])["threshold"], .7)

    def test_score_must_be_finite(self):
        with self.assertRaises(ValueError):
            evaluate([0, 1], [.1, float("nan")], .5)

    def test_pixel_overlap_retains_test_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for part, label, value in [
                ("test", "NORMAL", 9), ("test", "PNEUMONIA", 24),
                ("train", "NORMAL", 9), ("train", "PNEUMONIA", 40),
            ]:
                folder = root / part / label
                folder.mkdir(parents=True)
                Image.new("L", (4, 4), value).save(folder / "image.png")
            rows, removed = index_images(root)
            self.assertEqual(len(rows["test"]), 2)
            self.assertEqual(len(rows["train"]), 1)
            self.assertEqual(removed, [{"excluded": "train/NORMAL/image.png", "retained": "test/NORMAL/image.png"}])


if __name__ == "__main__":
    unittest.main()
