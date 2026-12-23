"""Numerical checks for the Monte Carlo transition rules and diagnostics."""

import unittest
import numpy as np

from monte_carlo import (
    autocorrelation, blocking_error, continuum_x2, euclidean_action,
    integrated_time, ising_energy, lattice_x2, local_action_change,
    run_ising, run_oscillator, shift_action_change,
)


class MonteCarloTests(unittest.TestCase):
    def test_ising_spin_flip_energy(self):
        spins = np.ones((4, 4), dtype=int)
        self.assertEqual(ising_energy(spins), -32)
        flipped = spins.copy()
        flipped[0, 0] *= -1
        self.assertEqual(ising_energy(flipped) - ising_energy(spins), 8)

    def test_local_and_global_action_changes(self):
        path = np.random.default_rng(123).normal(size=10)
        for i in (0, 3, 9):
            proposal = path[i] + 0.45
            changed = path.copy()
            changed[i] = proposal
            expected = euclidean_action(changed, 0.1) - euclidean_action(path, 0.1)
            for formula in (True, False):
                self.assertAlmostEqual(local_action_change(path, i, proposal, 0.1, formula),
                                       expected, places=12)
        shift = -0.3
        self.assertAlmostEqual(shift_action_change(path, shift, 0.1),
                               euclidean_action(path + shift, 0.1) - euclidean_action(path, 0.1),
                               places=12)

    def test_autocorrelation_matches_direct_sum(self):
        data = np.random.default_rng(123).normal(size=101)
        centered = data - data.mean()
        expected = [np.dot(centered[:-lag], centered[lag:]) / np.dot(centered, centered)
                    for lag in range(1, 10)]
        np.testing.assert_allclose(autocorrelation(data, 9), [1, *expected], atol=1e-12)
        tau, cutoff = integrated_time(np.r_[1.0, np.zeros(30)])
        self.assertEqual(tau, 1.0)
        self.assertEqual(cutoff, 10)

    def test_blocking_error(self):
        data = np.arange(12, dtype=float)
        means = np.array([1, 4, 7, 10])
        self.assertAlmostEqual(blocking_error(data, 3), np.std(means, ddof=1) / 2)

    def test_seeded_chains_and_bounds(self):
        initial = np.ones((4, 4), dtype=int)
        a = run_ising(initial, 2.0, 50, np.random.default_rng(12))
        b = run_ising(initial, 2.0, 50, np.random.default_rng(12))
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a[0], 1)
        self.assertTrue(np.all(np.abs(a) <= 1))
        self.assertTrue(np.all(initial == 1))
        c, local, shift = run_oscillator(1, 100, 0.7, np.random.default_rng(12), 1.0)
        self.assertEqual(len(c), 101)
        self.assertTrue(np.all(c >= 0))
        self.assertTrue(0 <= local <= 1 and 0 <= shift <= 1)

    def test_discrete_theory_converges(self):
        exact = continuum_x2(1)
        coarse = abs(lattice_x2(1, 0.1) - exact)
        fine = abs(lattice_x2(1, 0.05) - exact)
        self.assertLess(fine, coarse)
        self.assertLess(coarse, 0.01)


if __name__ == "__main__":
    unittest.main()
