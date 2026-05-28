from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iris_recognition.dataset import parse_sample_path


class DatasetParsingTests(unittest.TestCase):
    def test_parses_casia_filename(self) -> None:
        root = Path("CASIA-Iris")
        path = root / "012" / "R" / "S5012R08.jpg"

        sample = parse_sample_path(path, root)

        self.assertEqual(sample.subject_id, "012")
        self.assertEqual(sample.eye, "R")
        self.assertEqual(sample.image_id, "08")

    def test_uses_folder_subject_when_filename_is_generic(self) -> None:
        root = Path("data")
        path = root / "123" / "L" / "image_01.png"

        sample = parse_sample_path(path, root)

        self.assertEqual(sample.subject_id, "123")
        self.assertEqual(sample.eye, "L")


if __name__ == "__main__":
    unittest.main()
