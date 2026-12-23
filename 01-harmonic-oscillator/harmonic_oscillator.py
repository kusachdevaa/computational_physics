"""Numerical time evolution of a one-dimensional quantum harmonic oscillator.

Uses the exact real-time propagator on a discretized spatial grid.
All quantities are expressed in oscillator units (m = omega = hbar = 1).
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np


# Simulation parameters from the original PHYS 142 assignment.
X_MIN, X_MAX = -4.0, 4.0
N_INTERVALS = 600
N_STEPS = 128
PERIOD = 2 * np.pi
ALPHA = 2.0
X_START = 0.730
SNAPSHOT_STEPS = np.arange(0, 65, 8)


def initial_wavefunction(x, x_start, alpha):
    """Return a Gaussian wavefunction centered at x_start, with zero mean momentum."""
    return (alpha / np.pi)**0.25 * np.exp(-alpha / 2 * (x - x_start)**2)


def build_propagator(x, dt):
    """Return K(x_b, dt; x_a, 0) for every pair of grid points.

    Rows correspond to final positions x_b; columns to initial positions x_a.
    Broadcasting evaluates all position pairs at once in a complex matrix.
    """
    x_a = x[None, :]  # Shape: (1, number of grid points)
    x_b = x[:, None]  # Shape: (number of grid points, 1)

    coefficient = np.sqrt(1 / (2 * np.pi * 1j * np.sin(dt)))
    exponent = (1j / (2 * np.sin(dt))) * (
        (x_a**2 + x_b**2) * np.cos(dt) - 2 * x_a * x_b
    )
    return coefficient * np.exp(exponent)


def evolve_wavefunction(psi_initial, propagator, dx, n_steps):
    """Store the complex wavefunction at each time, including t = 0."""
    # Each row stores a complete wavefunction on the spatial grid.
    states = np.empty((n_steps + 1, psi_initial.size), dtype=complex)
    states[0] = psi_initial

    # Approximate the propagation integral with a discrete sum.
    # Do not renormalize: the norm is a useful numerical accuracy diagnostic.
    for n in range(n_steps):
        states[n + 1] = dx * (propagator @ states[n])

    return states


def calculate_observables(x, states, dx):
    """Return probability density, norm, mean position, and mean energies."""
    probability_density = np.abs(states)**2
    norm = dx * np.sum(probability_density, axis=1)
    mean_position = dx * np.sum(x * probability_density, axis=1)
    potential_energy = dx * np.sum(0.5 * x**2 * probability_density, axis=1)

    # Integration by parts gives <K> = (1/2) integral |dPsi/dx|^2 dx,
    # assuming negligible boundary contributions. Differentiate along x only.
    dpsi_dx = np.gradient(states, dx, axis=1)
    kinetic_energy = 0.5 * dx * np.sum(np.abs(dpsi_dx)**2, axis=1)
    total_energy = kinetic_energy + potential_energy

    return probability_density, norm, mean_position, potential_energy, kinetic_energy, total_energy


def analytical_reference(x, times, x_start, alpha):
    """Exact infinite-domain Gaussian position, energy, and density predictions."""
    mean_position = x_start * np.cos(times)
    # A real Gaussian has initial variances sigma_x^2=1/(2 alpha),
    # sigma_p^2=alpha/2 and zero position-momentum covariance.
    variance_x = np.cos(times)**2 / (2 * alpha) + alpha / 2 * np.sin(times)**2
    variance_p = np.sin(times)**2 / (2 * alpha) + alpha / 2 * np.cos(times)**2

    potential_energy = 0.5 * (mean_position**2 + variance_x)
    kinetic_energy = 0.5 * ((x_start * np.sin(times))**2 + variance_p)
    total_energy = potential_energy + kinetic_energy

    density = np.exp(
        -(x[None, :] - mean_position[:, None])**2 / (2 * variance_x[:, None])
    ) / np.sqrt(2 * np.pi * variance_x[:, None])

    return mean_position, potential_energy, kinetic_energy, total_energy, density


def save_plots(output_dir, x, times, states, mean_position, potential, kinetic,
               total, exact_position, exact_total, show=False):
    """Save position, energy, and wavefunction plots as PNG images."""
    plt.rcParams.update({
        "figure.figsize": (8, 4.8),
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.2,
    })

    fig, ax = plt.subplots()
    ax.plot(times, mean_position, color="#126782", linewidth=2, label="Numerical")
    ax.plot(times, exact_position, "--", color="#d97706", label="Analytical")
    ax.set(xlabel="Time", ylabel=r"Mean position $\langle x \rangle$",
           title="Mean position over one oscillator period")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "mean_position.png", dpi=180)

    fig, ax = plt.subplots()
    ax.plot(times, potential, label="Potential energy", color="#126782")
    ax.plot(times, kinetic, label="Kinetic energy", color="#d97706")
    ax.plot(times, total, label="Total energy", color="#303846", linewidth=2)
    ax.plot(times, exact_total, "--", color="#7c3aed", label="Exact total energy")
    ax.set(xlabel="Time", ylabel="Energy", title="Energy exchange and conservation")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "energy.png", dpi=180)

    fig, ax = plt.subplots()
    colors = plt.cm.viridis(np.linspace(0.05, 0.95, len(SNAPSHOT_STEPS)))
    for step, color in zip(SNAPSHOT_STEPS, colors):
        ax.plot(x, np.abs(states[step]), color=color, label=f"t = {times[step]:.2f}")
    ax.set(xlabel="Position", ylabel=r"Wavefunction magnitude $|\Psi(x,t)|$",
           title="Wavefunction evolution over half a period")
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "wavefunction_snapshots.png", dpi=180)

    if show:
        plt.show()
    plt.close("all")


def save_animation(output_dir, x, times, states):
    """Animate the magnitude of the wavefunction across all 129 time points."""
    fig, ax = plt.subplots(figsize=(7, 4), dpi=100)
    line, = ax.plot(x, np.abs(states[0]), color="#126782", linewidth=2)
    ax.set(xlim=(x[0], x[-1]), ylim=(0, 1.05 * np.max(np.abs(states))),
           xlabel="Position", ylabel=r"Wavefunction magnitude $|\Psi(x,t)|$")
    title = ax.set_title(f"Wavefunction at t = {times[0]:.3f}")
    fig.tight_layout()

    def update(frame):
        line.set_ydata(np.abs(states[frame]))
        title.set_text(f"Wavefunction at t = {times[frame]:.3f}")
        return line, title

    animation = FuncAnimation(fig, update, frames=len(times), interval=50)
    animation.save(output_dir / "wavefunction.gif", writer=PillowWriter(fps=20))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--skip-animation", action="store_true",
                        help="Generate plots and numerical results without a GIF.")
    parser.add_argument("--show", action="store_true", help="Display static plots.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    x = np.linspace(X_MIN, X_MAX, N_INTERVALS + 1)
    dx = (X_MAX - X_MIN) / N_INTERVALS
    dt = PERIOD / N_STEPS
    times = np.arange(N_STEPS + 1) * dt

    # Part A: compose eight short-time kernels. Seven intermediate
    # spatial integrations contribute the factor dx**7.
    propagator = build_propagator(x, dt)
    propagator_8dt = dx**7 * np.linalg.matrix_power(propagator, 8)
    print(f"Eight-step propagator shape: {propagator_8dt.shape}")

    # Parts B-E: propagate once and reuse the same states for every observable.
    psi_initial = initial_wavefunction(x, X_START, ALPHA).astype(complex)
    states = evolve_wavefunction(psi_initial, propagator, dx, N_STEPS)
    density, norm, position, potential, kinetic, total = calculate_observables(x, states, dx)
    ref_position, ref_potential, ref_kinetic, ref_total, ref_density = analytical_reference(
        x, times, X_START, ALPHA
    )

    # Compare with the closed-form infinite-domain solution.
    sampled_density = density[SNAPSHOT_STEPS]
    sampled_reference = ref_density[SNAPSHOT_STEPS]
    diagnostics = {
        "max_abs_position_error": float(np.max(np.abs(position - ref_position))),
        "max_abs_potential_energy_error": float(np.max(np.abs(potential - ref_potential))),
        "max_abs_kinetic_energy_error": float(np.max(np.abs(kinetic - ref_kinetic))),
        "max_abs_total_energy_error": float(np.max(np.abs(total - ref_total))),
        "max_abs_norm_deviation": float(np.max(np.abs(norm - 1))),
        "max_density_error_relative_to_reference_peak": float(
            np.max(np.abs(sampled_density - sampled_reference)) / np.max(sampled_reference)
        ),
    }

    # Retain the original numerical output fields while removing the student ID.
    center_row = propagator_8dt[N_INTERVALS // 2]
    results = {
        "x_start": X_START,
        "alpha": ALPHA,
        "x": x.tolist(),
        "time": times.tolist(),
        "dx": dx,
        "dt": dt,
        "K8eps_row": {"re": center_row.real.tolist(), "im": center_row.imag.tolist()},
        "x_mean": position.tolist(),
        "V": potential.tolist(),
        "K": kinetic.tolist(),
        "E": total.tolist(),
        "norm": norm.tolist(),
        "snapshot_times": times[SNAPSHOT_STEPS].tolist(),
        "P": sampled_density.tolist(),
        "diagnostics": diagnostics,
    }

    with (args.output_dir / "results.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    save_plots(args.output_dir, x, times, states, position, potential, kinetic,
               total, ref_position, ref_total, show=args.show)
    if not args.skip_animation:
        save_animation(args.output_dir, x, times, states)

    for name, value in diagnostics.items():
        print(f"{name}: {value:.6e}")
    print(f"Results written to {args.output_dir}")


if __name__ == "__main__":
    main()
