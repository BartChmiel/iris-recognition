from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iris_recognition.config import MatchingConfig
from iris_recognition.encoding import IrisCode
from iris_recognition.matching import masked_hamming_distance


class MatchingTests(unittest.TestCase):
    def test_hamming_distance_with_mask(self) -> None:
        a = IrisCode(
            bits=np.array([[[False], [True], [True], [False]]]),
            mask=np.array([[[True], [True], [False], [True]]]),
        )
        b = IrisCode(
            bits=np.array([[[False], [False], [True], [True]]]),
            mask=np.array([[[True], [True], [True], [True]]]),
        )

        distance = masked_hamming_distance(a, b, MatchingConfig(max_shift=0, shift_step=1))

        self.assertAlmostEqual(distance, 2 / 3)

    def test_rotation_shift_can_reduce_distance(self) -> None:
        bits = np.array([[[False], [True], [False], [True]]])
        mask = np.ones_like(bits, dtype=bool)
        probe = IrisCode(bits=bits, mask=mask)
        shifted = IrisCode(bits=np.roll(bits, shift=1, axis=1), mask=mask)

        distance = masked_hamming_distance(probe, shifted, MatchingConfig(max_shift=1, shift_step=1))

        self.assertAlmostEqual(distance, 0.0)


if __name__ == "__main__":
    unittest.main()
