"""Quantum tunneling in a symmetric quartic double-well potential.

Compare midpoint path-integral evolution with finite-difference eigenstates
and local harmonic approximations. Units: mass = hbar = 1.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh
from threadpoolctl import threadpool_limits

ALPHA = 0.3892
DT = np.pi / 128
OMEGA = 2 * np.sqrt(2)
N_INTERVALS = 600
ALPHA_SWEEP = (0.30, 0.35, 0.40, 0.45, 0.50)


def make_grid(half_width=4, n_intervals=N_INTERVALS):
    """Return the position grid and spacing, including both endpoints."""
    return np.linspace(-half_width, half_width, n_intervals + 1), 2 * half_width / n_intervals


def potential(x, alpha):
    """Quartic double well with minima at +/- 1/sqrt(alpha)."""
    return alpha * x**4 - 2 * x**2 + 1 / alpha


def gaussian_state(x, alpha, side=1):
    """Ground-state Gaussian of the local harmonic well on the chosen side."""
    center = side / np.sqrt(alpha)
    return (OMEGA / np.pi)**0.25 * np.exp(-OMEGA / 2 * (x - center)**2)


def normalize(psi, dx):
    """Normalize a wavefunction using the discrete spatial integral."""
    return psi / np.sqrt(dx * np.sum(np.abs(psi)**2))


def build_propagator(x, alpha, dt=DT):
    """Build the complex midpoint kernel (rows: final x; columns: initial x).

    The position-independent prefactor is omitted because each propagated
    wavefunction is normalized explicitly.
    """
    x_a = x[None, :]  # (1, N)
    x_b = x[:, None]  # (N, 1)
    midpoint = (x_a + x_b) / 2
    action = (x_b - x_a)**2 / (2 * dt) - dt * potential(midpoint, alpha)
    return np.exp(1j * action)


def propagate(x, dx, kernel, psi_initial, n_steps, snapshot_indices=()):
    """Evolve the state, recording mean positions and requested densities."""
    psi = normalize(psi_initial.astype(complex), dx)
    means = np.empty(n_steps + 1)
    snapshots = {}
    requested = set(snapshot_indices)
    for n in range(n_steps + 1):
        density = np.abs(psi)**2
        means[n] = dx * np.sum(x * density)
        if n in requested:
            snapshots[n] = density.copy()
        if n < n_steps:
            psi = normalize(dx * (kernel @ psi), dx)
    return means, snapshots


def build_hamiltonian(x, dx, alpha):
    """Centered three-point approximation to H = -1/2 d²/dx² + V.

    All grid points remain unknowns. Missing exterior neighbors correspond
    to zero wavefunction values one grid step outside the domain.
    """
    main = 1 / dx**2 + potential(x, alpha)
    off = np.full(x.size - 1, -1 / (2 * dx**2))
    return diags([off, main, off], [-1, 0, 1], format="csc")


def lowest_eigenstates(hamiltonian, x, dx):
    """Solve for the lowest two eigenvalues with shift-invert near zero."""
    energies, vectors = eigsh(hamiltonian, k=2, sigma=0, which="LM",
                              v0=np.linspace(1, 2, x.size))
    order = np.argsort(energies)
    energies = energies[order]
    phi0 = normalize(vectors[:, order[0]], dx)
    phi1 = normalize(vectors[:, order[1]], dx)
    # Fix the arbitrary eigenvector signs to define a right-localized state.
    if phi0[x.size // 2] < 0:
        phi0 = -phi0
    if phi1[np.argmin(np.abs(x - 2))] < 0:
        phi1 = -phi1
    return energies, phi0, phi1


def expectation_energy(psi, hamiltonian, dx):
    """Rayleigh quotient, including the normalization denominator."""
    return float((dx * np.vdot(psi, hamiltonian @ psi) /
                  (dx * np.vdot(psi, psi))).real)


def eigenstate_evolution(times, energies, phi0, phi1):
    """Time-dependent equal superposition of the two lowest eigenstates."""
    times = np.asarray(times)
    return (np.exp(-1j * energies[0] * times[..., None]) * phi0 +
            np.exp(-1j * energies[1] * times[..., None]) * phi1) / np.sqrt(2)


def minimum_in_window(times, means, start, stop):
    """Locate the lowest sampled mean position within a specified window."""
    indices = np.flatnonzero((times >= start) & (times <= stop))
    return int(indices[np.argmin(means[indices])])


def slow_tunneling_minimum(times, means, predicted_time):
    """Identify the slow minimum, then select the nearby raw-curve minimum.

    The two-state prediction defines a search window, not the measured time.
    Gaussian smoothing separates faster fluctuations from the slow transfer.
    """
    smooth = gaussian_filter1d(means, sigma=60)
    index = minimum_in_window(times, smooth, 0.5 * predicted_time, 1.5 * predicted_time)
    index = minimum_in_window(times, means, times[index] - 2, times[index] + 2)
    return index, smooth


def eigenvalue_checks():
    """Compare literature benchmark energies and study grid convergence."""
    # Reference energies from Banerjee & Bhatnagar (1978), Table I:
    # lambda = alpha / 4, as used in the coursework comparison.
    benchmarks = []
    for alpha, reference in [
        (0.4, [1.2345071627860, 1.3469408689225]),
        (0.6, [1.0624992479565, 1.4210868905393]),
    ]:
        x, dx = make_grid()
        energies, _, _ = lowest_eigenstates(build_hamiltonian(x, dx, alpha), x, dx)
        benchmarks.append({"alpha": alpha, "numerical": energies.tolist(),
                           "reference": reference,
                           "absolute_errors": np.abs(energies - reference).tolist()})

    convergence = []
    for label, width, intervals in [
        ("Original", 4, 600), ("Half spacing", 4, 1200), ("Larger box", 6, 900)
    ]:
        x, dx = make_grid(width, intervals)
        energies, _, _ = lowest_eigenstates(build_hamiltonian(x, dx, ALPHA), x, dx)
        convergence.append({"grid": label, "dx": dx, "E0": float(energies[0]),
                            "E1": float(energies[1]), "gap": float(np.diff(energies)[0])})
    for row in convergence:
        row["gap_change"] = row["gap"] - convergence[0]["gap"]
    return benchmarks, convergence


def parameter_sweep(x, dx):
    """Test the two-state tunneling-time prediction for five well shapes."""
    rows = []
    curves = {}
    for alpha in ALPHA_SWEEP:
        energies, phi0, phi1 = lowest_eigenstates(build_hamiltonian(x, dx, alpha), x, dx)
        gap = float(energies[1] - energies[0])
        predicted = np.pi / gap
        initial = normalize(gaussian_state(x, alpha), dx)
        fraction = float(abs(dx * np.vdot(phi0, initial))**2 +
                         abs(dx * np.vdot(phi1, initial))**2)
        n_steps = int(np.ceil(1.5 * predicted / DT))
        times = np.arange(n_steps + 1) * DT
        means, _ = propagate(x, dx, build_propagator(x, alpha), initial, n_steps)
        index, smooth = slow_tunneling_minimum(times, means, predicted)
        measured = float(times[index])
        rows.append({"alpha": alpha, "gap": gap, "predicted_time": predicted,
                     "measured_time": measured, "mean_at_minimum": float(means[index]),
                     "relative_error_percent": 100 * abs(measured - predicted) / predicted,
                     "two_state_fraction": fraction})
        if alpha in (ALPHA_SWEEP[0], ALPHA_SWEEP[-1]):
            curves[alpha] = (times, means, smooth, index)
        print(f"alpha={alpha:.2f}: gap={gap:.6f}, measured time={measured:.3f}", flush=True)
    return rows, curves


def save_figure(fig, output_dir, filename):
    fig.tight_layout()
    fig.savefig(output_dir / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main(output_dir, skip_sweep=False):
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.figsize": (8, 4.6), "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.2})
    blue, orange, dark = "#126782", "#d97706", "#303846"
    x, dx = make_grid()
    H = build_hamiltonian(x, dx, ALPHA)
    energies, phi0, phi1 = lowest_eigenstates(H, x, dx)
    gap = float(energies[1] - energies[0])
    predicted = np.pi / gap
    period = 2 * predicted
    kernel = build_propagator(x, ALPHA)
    psi_plus = gaussian_state(x, ALPHA)
    psi_minus = gaussian_state(x, ALPHA, -1)

    # Localized Gaussian evolution: preserve the original 4096 steps
    # and original search window for the first major leftward minimum.
    times_a = np.arange(4097) * DT
    means_a, _ = propagate(x, dx, kernel, psi_plus, 4096)
    minimum_a = minimum_in_window(times_a, means_a, 20, 40)
    smooth_a = gaussian_filter1d(means_a, sigma=60)
    fig, ax = plt.subplots()
    ax.plot(times_a, means_a, color=blue, linewidth=1, label="Midpoint path integral")
    ax.plot(times_a, smooth_a, color=orange, linewidth=1.8, label="Smoothed trajectory")
    ax.scatter(times_a[minimum_a], means_a[minimum_a], c=dark, zorder=4,
               label=f"Measured minimum: t = {times_a[minimum_a]:.2f}")
    ax.set(xlabel="Time", ylabel=r"Mean position $\langle x\rangle$",
           title="Tunneling from a localized Gaussian")
    ax.legend()
    save_figure(fig, output_dir, "gaussian_tunneling.png")

    # Finite-difference eigenstates and harmonic approximation.
    psi_s = (psi_plus + psi_minus) / np.sqrt(2)
    psi_a = (psi_plus - psi_minus) / np.sqrt(2)
    E_s, E_a = expectation_energy(psi_s, H, dx), expectation_energy(psi_a, H, dx)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
    axes[0].plot(x, potential(x, ALPHA), color=dark)
    axes[0].axhline(energies[0], color=blue, linestyle="--", label="E0")
    axes[0].axhline(energies[1], color=orange, linestyle="--", label="E1")
    axes[0].set(ylabel="Energy", ylim=(0, 5), title="Quartic potential and lowest eigenstates")
    axes[0].legend()
    axes[1].plot(x, phi0, color=blue, label="Ground state")
    axes[1].plot(x, phi1, color=orange, label="First excited state")
    axes[1].set(xlabel="Position", ylabel="Wavefunction")
    axes[1].legend()
    save_figure(fig, output_dir, "eigenstates.png")

    fig, ax = plt.subplots()
    ax.semilogy(x, np.abs(phi0), color=blue, label="Numerical ground state")
    ax.semilogy(x, np.abs(normalize(psi_s, dx)), "--", color=orange,
                label="Harmonic approximation")
    ax.axvline(0, color=dark, alpha=0.5, linestyle=":")
    ax.set(xlabel="Position", ylabel="Wavefunction magnitude",
           title="Ground-state comparison on a logarithmic scale")
    ax.legend()
    save_figure(fig, output_dir, "harmonic_approximation.png")

    # Compare the two methods using identical, right-localized initial states.
    n_steps_d = int(np.ceil(period / DT))
    times_d = np.arange(n_steps_d + 1) * DT
    snapshot_indices = np.rint(np.array([0, predicted, period]) / DT).astype(int)
    eigen_states = eigenstate_evolution(times_d, energies, phi0, phi1)
    means_eig = dx * np.sum(x * np.abs(eigen_states)**2, axis=1)
    x01 = dx * np.sum(phi0 * x * phi1)
    cosine_error = float(np.max(np.abs(means_eig - x01 * np.cos(gap * times_d))))
    means_pi, snapshots = propagate(x, dx, kernel, (phi0 + phi1) / np.sqrt(2),
                                    n_steps_d, snapshot_indices)
    valid = np.flatnonzero(times_d <= period)
    max_index = valid[np.argmax(np.abs(means_pi[valid] - means_eig[valid]))]
    discrepancy = float(abs(means_pi[max_index] - means_eig[max_index]))

    fig, ax = plt.subplots()
    ax.plot(times_d, means_eig, color=blue, linewidth=2, label="Eigenstate evolution")
    ax.plot(times_d, means_pi, "--", color=orange, label="Midpoint path integral")
    ax.axvline(predicted, color=dark, linestyle=":", label="Predicted tunneling time")
    ax.set(xlabel="Time", ylabel=r"Mean position $\langle x\rangle$",
           title="Two-state evolution: comparison of methods")
    ax.legend()
    save_figure(fig, output_dir, "method_comparison.png")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, index in zip(axes, snapshot_indices):
        ax.plot(x, np.abs(eigen_states[index])**2, color=blue, label="Eigenstates")
        ax.plot(x, snapshots[index], "--", color=orange, label="Path integral")
        ax.set(xlabel="Position", title=f"t = {times_d[index]:.2f}")
    axes[0].set_ylabel("Probability density")
    axes[0].legend(fontsize=8)
    save_figure(fig, output_dir, "density_comparison.png")

    benchmarks, convergence = eigenvalue_checks()
    export_steps = np.arange(0, 2049, 64)
    export_times = export_steps * DT
    results = {
        "alpha": ALPHA, "dx": dx, "dt": DT,
        "x": x.tolist(), "export_times": export_times.tolist(),
        "x_mean_pi": means_a[export_steps].tolist(),
        "t_tunnel": float(times_a[minimum_a]), "mean_at_tunnel": float(means_a[minimum_a]),
        "E0": float(energies[0]), "E1": float(energies[1]), "delta_E": gap,
        "phi0": phi0.tolist(), "phi1": phi1.tolist(), "E_S": E_s, "E_A": E_a,
        "harmonic_gap_relative_error": abs(E_a - E_s - gap) / gap,
        "x_mean_eig": (x01 * np.cos(gap * export_times)).tolist(),
        "predicted_tunnel_time": predicted, "period": period,
        "cosine_max_error": cosine_error, "method_max_position_error": discrepancy,
        "method_max_error_time": float(times_d[max_index]),
        "path_integral_mean_at_max_error": float(means_pi[max_index]),
        "eigenstate_mean_at_max_error": float(means_eig[max_index]),
        "benchmark_energies": benchmarks, "grid_convergence": convergence,
    }

    if not skip_sweep:
        rows, curves = parameter_sweep(x, dx)
        results["parameter_sweep"] = rows
        results["delta_E_list"] = [row["gap"] for row in rows]
        results["t_tunnel_list"] = [row["measured_time"] for row in rows]
        gaps = np.array(results["delta_E_list"])
        gap_axis = np.geomspace(gaps.min(), gaps.max(), 100)
        fig, ax = plt.subplots()
        ax.loglog(gap_axis, np.pi / gap_axis, color=blue, label=r"Prediction $\pi/\Delta E$")
        ax.loglog(gaps, results["t_tunnel_list"], "o", color=orange, label="Measured Gaussian")
        ax.set(xlabel="Energy gap", ylabel="Tunneling time", title="Tunneling-time scaling")
        ax.legend()
        save_figure(fig, output_dir, "tunneling_scaling.png")

        fig, axes = plt.subplots(2, 1, figsize=(8, 6))
        for ax, (alpha, (times, means, smooth, index)) in zip(axes, curves.items()):
            ax.plot(times, means, color=blue, linewidth=1, label="Numerical")
            ax.plot(times, smooth, color=orange, label="Smoothed")
            ax.scatter(times[index], means[index], c=dark, zorder=3)
            ax.set(xlabel="Time", ylabel="Mean position", title=f"alpha = {alpha:.2f}")
        axes[0].legend()
        save_figure(fig, output_dir, "higher_state_effects.png")

    with (output_dir / "results.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    print(f"Energy gap: {gap:.9f}")
    print(f"Measured / predicted tunneling time: {times_a[minimum_a]:.5f} / {predicted:.5f}")
    print(f"Maximum two-method position difference: {discrepancy:.8f}")
    print(f"Results written to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--skip-sweep", action="store_true", help="Skip the five-alpha comparison.")
    args = parser.parse_args()
    # Dense matrix-vector multiplications can be slower with excessive BLAS threads.
    with threadpool_limits(limits=1):
        main(args.output_dir, args.skip_sweep)
