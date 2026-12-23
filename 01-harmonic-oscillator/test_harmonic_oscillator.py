"""Regression checks against the original implementation and exact solution."""

import unittest

import numpy as np

from harmonic_oscillator import (
    ALPHA, N_INTERVALS, N_STEPS, PERIOD, SNAPSHOT_STEPS, X_MAX, X_MIN,
    X_START, analytical_reference, build_propagator, calculate_observables,
    evolve_wavefunction, initial_wavefunction,
)


class HarmonicOscillatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = np.linspace(X_MIN, X_MAX, N_INTERVALS + 1)
        cls.dx = (X_MAX - X_MIN) / N_INTERVALS
        cls.dt = PERIOD / N_STEPS
        cls.times = np.arange(N_STEPS + 1) * cls.dt
        cls.kernel = build_propagator(cls.x, cls.dt)
        initial = initial_wavefunction(cls.x, X_START, ALPHA)
        cls.states = evolve_wavefunction(initial, cls.kernel, cls.dx, N_STEPS)
        cls.observables = calculate_observables(cls.x, cls.states, cls.dx)
        cls.reference = analytical_reference(cls.x, cls.times, X_START, ALPHA)

    def test_propagator_matches_original_nested_loop(self):
        # Independently reconstruct the originally submitted scalar-loop kernel.
        original = np.empty_like(self.kernel)
        coefficient = np.sqrt(1 / (2 * np.pi * 1j * np.sin(self.dt)))
        for b, x_b in enumerate(self.x):
            for a, x_a in enumerate(self.x):
                exponent = (1j / (2 * np.sin(self.dt))) * (
                    (x_a**2 + x_b**2) * np.cos(self.dt) - 2 * x_a * x_b
                )
                original[b, a] = coefficient * np.exp(exponent)

        np.testing.assert_allclose(self.kernel, original, atol=1e-12, rtol=1e-12)
        row = N_INTERVALS // 2
        actual_row = (self.dx**7 * np.linalg.matrix_power(self.kernel, 8))[row]
        original_row = (self.dx**7 * np.linalg.matrix_power(original, 8))[row]
        np.testing.assert_allclose(actual_row, original_row, atol=1e-12, rtol=1e-12)

    def test_shapes(self):
        self.assertEqual(self.kernel.shape, (601, 601))
        self.assertEqual(self.states.shape, (129, 601))
        self.assertEqual(self.observables[0][SNAPSHOT_STEPS].shape, (9, 601))

    def test_analytical_accuracy(self):
        density, norm, position, potential, kinetic, total = self.observables
        ref_position, ref_potential, ref_kinetic, ref_total, ref_density = self.reference

        # Tolerances for Parts B-D from the original assignment's autograder.
        for actual, expected, tolerance in [
            (position, ref_position, 5e-3),
            (potential, ref_potential, 2e-2),
            (kinetic, ref_kinetic, 3e-2),
            (total, ref_total, 3e-2),
        ]:
            self.assertLess(np.max(np.abs(actual - expected)), tolerance)

        reference_snapshots = ref_density[SNAPSHOT_STEPS]
        density_error = np.max(np.abs(density[SNAPSHOT_STEPS] - reference_snapshots))
        self.assertLess(density_error / np.max(reference_snapshots), 5e-2)

        # Additional check: probability remains close to one without normalization.
        self.assertLess(np.max(np.abs(norm - 1)), 1e-3)


if __name__ == "__main__":
    unittest.main()
