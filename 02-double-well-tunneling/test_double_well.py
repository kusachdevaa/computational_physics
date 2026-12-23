"""Numerical regression and consistency tests for the double-well simulation."""

import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from double_well import (
    ALPHA, DT, build_hamiltonian, build_propagator, eigenstate_evolution,
    expectation_energy, gaussian_state, lowest_eigenstates, make_grid,
    minimum_in_window, normalize, potential, propagate,
)


class DoubleWellTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.dx = make_grid()
        cls.H = build_hamiltonian(cls.x, cls.dx, ALPHA)
        cls.energies, cls.phi0, cls.phi1 = lowest_eigenstates(cls.H, cls.x, cls.dx)

    def test_eigenvalues_and_normalization(self):
        # Reference values recorded in the original numerical calculation.
        np.testing.assert_allclose(self.energies, [1.243855375001, 1.345046079269],
                                   rtol=0, atol=1e-9)
        states = np.column_stack([self.phi0, self.phi1])
        np.testing.assert_allclose(self.dx * states.T @ states, np.eye(2), atol=1e-10)
        np.testing.assert_allclose(self.H @ states, states * self.energies, atol=1e-8)

    def test_potential_minima_and_symmetry(self):
        centers = np.array([-1 / np.sqrt(ALPHA), 1 / np.sqrt(ALPHA)])
        np.testing.assert_allclose(potential(centers, ALPHA), 0, atol=1e-12)
        np.testing.assert_allclose(self.phi0, self.phi0[::-1], atol=1e-10)
        np.testing.assert_allclose(self.phi1, -self.phi1[::-1], atol=1e-10)

    def test_harmonic_rayleigh_quotients(self):
        right = gaussian_state(self.x, ALPHA)
        left = gaussian_state(self.x, ALPHA, -1)
        Es = expectation_energy((right + left) / np.sqrt(2), self.H, self.dx)
        Ea = expectation_energy((right - left) / np.sqrt(2), self.H, self.dx)
        np.testing.assert_allclose([Es, Ea], [1.444541513411, 1.456785389842],
                                   rtol=0, atol=1e-9)

    def test_two_state_cosine(self):
        times = np.linspace(0, 60, 301)
        states = eigenstate_evolution(times, self.energies, self.phi0, self.phi1)
        means = self.dx * np.sum(self.x * np.abs(states)**2, axis=1)
        x01 = self.dx * np.sum(self.phi0 * self.x * self.phi1)
        np.testing.assert_allclose(means, x01 * np.cos(np.diff(self.energies)[0] * times),
                                   atol=1e-10)

    def test_midpoint_propagation(self):
        kernel = build_propagator(self.x, ALPHA)
        for b, a in [(0, 0), (151, 410), (600, 0), (300, 300)]:
            xa, xb = self.x[a], self.x[b]
            expected = np.exp(1j * ((xb - xa)**2 / (2 * DT)
                                    - DT * potential((xa + xb) / 2, ALPHA)))
            np.testing.assert_allclose(kernel[b, a], expected, atol=1e-12)
        initial = normalize(gaussian_state(self.x, ALPHA), self.dx)
        n_steps = 4096
        means, snapshots = propagate(self.x, self.dx, kernel, initial, n_steps, (0, 128))
        times = np.arange(n_steps + 1) * DT
        minimum = minimum_in_window(times, means, 20, 40)
        self.assertAlmostEqual(times[minimum], 28.200702804489627, places=8)
        self.assertAlmostEqual(means[minimum], -1.5121246437587268, places=8)
        for density in snapshots.values():
            self.assertAlmostEqual(self.dx * np.sum(density), 1, places=12)


if __name__ == "__main__":
    unittest.main()
