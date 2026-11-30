"""Regression for right-open phase grids and the common SM12 support."""
import unittest
from unittest.mock import patch

import numpy as np

from qspace import prepared


class RoundTripTest(unittest.TestCase):
    def test_all_grids_use_the_same_native_positions_without_extrapolation(self):
        interpolate = np.interp
        for duration in (2, 32, 56, 75, 128):
            # The transition at the right edge makes accidental endpoint extension consequential.
            native = np.arange(duration + 1)
            samples = np.sin(native / 9)
            samples[-2:] += [5., 40.]
            common = native[:duration * 31 // 32 + 1]
            for points in prepared.PHASE_GRIDS:
                with self.subTest(duration=duration, points=points):
                    calls = []

                    def check(query, nodes, values, **kwargs):
                        self.assertGreaterEqual(query.min(), nodes[0])
                        self.assertLessEqual(query.max(), nodes[-1])
                        self.assertTrue(np.isnan(kwargs["left"]))
                        self.assertTrue(np.isnan(kwargs["right"]))
                        calls.append(query.copy())
                        return interpolate(query, nodes, values, **kwargs)

                    with patch.object(prepared.np, "interp", side_effect=check):
                        actual = prepared.round_trip(samples, points)
                    np.testing.assert_array_equal(calls[1], common)
                    self.assertLess(calls[0][-1], duration)
                    # Independently reconstruct with the historical affine indexing.
                    grid = interpolate(np.linspace(0, duration, points, endpoint=False), native, samples)
                    index = common * points / duration
                    left = np.minimum(index.astype(int), points - 2)
                    expected = grid[left] + (grid[left + 1] - grid[left]) * (index - left)
                    expected_rmse = np.sqrt(np.mean((expected - samples[common]) ** 2))
                    self.assertAlmostEqual(actual, expected_rmse, places=12)


if __name__ == "__main__":
    unittest.main()
