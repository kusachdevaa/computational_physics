"""Metropolis Monte Carlo for the Ising model and quantum harmonic oscillator."""

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SEED = 12345
L = 20
DT = 0.1
TEMPERATURES = np.arange(1.0, 4.01, 0.2)
BETAS = (0.5, 1.0, 2.0, 4.0)


def ising_energy(spins):
    """Compute the zero-field Ising energy (J=1), counting each bond once."""
    return -np.sum(spins * (np.roll(spins, 1, axis=0) + np.roll(spins, 1, axis=1)))


def run_ising(initial_spins, temperature, n_sweeps, rng):
    """Random-site single-spin Metropolis with periodic boundaries.

    Pre-generate proposals and acceptance uniforms in small batches to reduce
    random-number overhead. This changes the seeded trajectory relative to
    drawing each number inside the loop, but not the transition rule.
    """
    size = initial_spins.shape[0]
    n = size * size
    # Precompute the four periodic neighbors of each flattened lattice site.
    neighbors = []
    for i in range(size):
        for j in range(size):
            neighbors.append((((i - 1) % size) * size + j,
                              ((i + 1) % size) * size + j,
                              i * size + (j - 1) % size,
                              i * size + (j + 1) % size))
    spins = initial_spins.ravel().tolist()
    total = sum(spins)
    history = np.empty(n_sweeps + 1)
    history[0] = total / n
    p4, p8 = math.exp(-4 / temperature), math.exp(-8 / temperature)

    for first in range(0, n_sweeps, 100):
        count = min(100, n_sweeps - first)
        sites = rng.integers(0, n, size=(count, n)).tolist()
        uniforms = rng.random((count, n)).tolist()
        for offset, (site_row, uniform_row) in enumerate(zip(sites, uniforms)):
            # One sweep is N attempted updates, with replacement.
            for site, uniform in zip(site_row, uniform_row):
                a, b, c, d = neighbors[site]
                spin = spins[site]
                delta = 2 * spin * (spins[a] + spins[b] + spins[c] + spins[d])
                if delta <= 0 or (delta == 4 and uniform < p4) or (delta == 8 and uniform < p8):
                    spins[site] = -spin
                    total -= 2 * spin
            history[first + offset + 1] = total / n
    return history


def euclidean_action(path, dt):
    """Discretized closed-path action, with m = hbar = omega = 1."""
    return np.sum((np.roll(path, -1) - path)**2 / (2 * dt) + 0.5 * dt * path**2)


def local_action_change(path, i, proposed, dt, single_formula=False):
    """Action change from the two adjacent kinetic links and local potential."""
    old = path[i]
    left = path[(i - 1) % len(path)]
    right = path[(i + 1) % len(path)]
    if single_formula:
        # Preserve the arithmetic used by the original single-slice chain.
        previous = (old - left)**2 / (2 * dt) + (right - old)**2 / (2 * dt) + dt * (0.5 * old**2)
        updated = (proposed - left)**2 / (2 * dt) + (right - proposed)**2 / (2 * dt) + dt * (0.5 * proposed**2)
        return updated - previous
    return ((proposed - left)**2 + (right - proposed)**2 -
            (old - left)**2 - (right - old)**2) / (2 * dt) + 0.5 * dt * (proposed**2 - old**2)


def shift_action_change(path, shift, dt):
    """A common shift leaves kinetic links unchanged; only V contributes."""
    return dt * (shift * np.sum(path) + 0.5 * len(path) * shift**2)


def run_oscillator(beta, n_sweeps, h, rng, h_shift=None, dt=DT):
    """Sample closed imaginary-time paths, optionally adding a global shift."""
    n = int(round(beta / dt))
    if n < 2 or not np.isclose(n * dt, beta):
        raise ValueError("beta must be an integer multiple of dt with at least two slices.")
    path = np.zeros(n)
    history = np.empty(n_sweeps + 1)
    history[0] = 0.0
    accepted_local = accepted_shift = 0
    for sweep in range(n_sweeps):
        # Random permutation attempts every time slice once per sweep.
        for i in rng.permutation(n):
            proposal = path[i] + rng.uniform(-h, h)
            change = local_action_change(path, i, proposal, dt, h_shift is None)
            if change <= 0 or rng.random() < np.exp(-change):
                path[i] = proposal
                accepted_local += 1
        if h_shift is not None:
            shift = rng.uniform(-h_shift, h_shift)
            change = shift_action_change(path, shift, dt)
            if change <= 0 or rng.random() < np.exp(-change):
                path += shift
                accepted_shift += 1
        history[sweep + 1] = np.mean(path**2)
    return history, accepted_local / (n_sweeps * n), accepted_shift / n_sweeps if h_shift is not None else None


def autocorrelation(data, max_lag=2000):
    """Biased normalized autocorrelation using zero-padded FFT convolution."""
    centered = np.asarray(data) - np.mean(data)
    n = len(centered)
    transform = np.fft.rfft(centered, n=2 * n)
    products = np.fft.irfft(transform * np.conj(transform), n=2 * n)
    if products[0] <= 0:
        raise ValueError("Autocorrelation requires nonconstant data.")
    return products[:min(max_lag, n - 1) + 1] / products[0]


def integrated_time(rho):
    """Estimate tau=1+2 sum rho using a self-consistent 5*tau window."""
    tau = 1.0
    cutoff = len(rho) - 1
    for lag in range(1, len(rho)):
        tau += 2 * rho[lag]
        if lag >= 5 * tau and lag >= 10:
            cutoff = lag
            break
    return float(1 + 2 * np.sum(rho[1:cutoff + 1])), cutoff


def blocking_error(data, block_size):
    """Estimate standard error from nonoverlapping block means."""
    n_blocks = len(data) // block_size
    if n_blocks < 2:
        raise ValueError("At least two complete blocks are required.")
    means = np.asarray(data[:n_blocks * block_size]).reshape(n_blocks, block_size).mean(axis=1)
    return float(np.std(means, ddof=1) / np.sqrt(n_blocks))


def continuum_x2(beta):
    return 0.5 / np.tanh(beta / 2)


def lattice_x2(beta, dt=DT):
    """Exact Gaussian expectation for the discretized periodic action."""
    n = int(round(beta / dt))
    modes = np.arange(n)
    eigenvalues = dt + 4 * np.sin(np.pi * modes / n)**2 / dt
    return float(np.mean(1 / eigenvalues))


def summarize(history, burn_in, block_size, beta):
    kept = history[burn_in + 1:]
    rho = autocorrelation(kept)
    tau, cutoff = integrated_time(rho)
    result = {
        "beta": beta, "retained_sweeps": len(kept), "mean_x2": float(np.mean(kept)),
        "blocking_error": blocking_error(kept, block_size),
        "naive_error": float(np.std(kept, ddof=1) / np.sqrt(len(kept))),
        "block_size": block_size, "tau_int": tau, "autocorrelation_cutoff": cutoff,
        "effective_samples": len(kept) / tau,
        "continuum_x2": float(continuum_x2(beta)), "discrete_x2": lattice_x2(beta),
    }
    return result, rho, kept


def save(fig, directory, name):
    fig.tight_layout()
    fig.savefig(directory / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def ising_study(directory):
    seed = SEED
    up = np.ones((L, L), dtype=int)
    random = np.random.default_rng(seed).choice([-1, 1], size=(L, L))
    a = run_ising(up, 2, 5000, np.random.default_rng(seed + 1))
    b = run_ising(random, 2, 5000, np.random.default_rng(seed + 2))
    fig, axes = plt.subplots(2, 1, figsize=(9, 6))
    for ax, stop in zip(axes, (5001, 1001)):
        ax.plot(a[:stop], label="All-up initial state", linewidth=0.75)
        ax.plot(b[:stop], label="Random initial state", linewidth=0.75)
        ax.axvline(200, color="#303846", linestyle=":", label="Burn-in")
        ax.set(xlabel="MCMC sweep", ylabel="Magnetization per spin")
    axes[0].set_title("Ising model at T = 2: equilibration comparison")
    axes[0].legend(fontsize=8)
    save(fig, directory, "ising_equilibration.png")
    means, deviations = [], []
    for i, temperature in enumerate(TEMPERATURES):
        history = run_ising(up, temperature, 5000, np.random.default_rng(seed + 100 + i))
        absolute_m = np.abs(history[501:])
        means.append(float(np.mean(absolute_m)))
        deviations.append(float(np.std(absolute_m, ddof=1)))
        print(f"Ising T={temperature:.1f}: mean |m|={means[-1]:.4f}", flush=True)
    fig, ax = plt.subplots()
    ax.errorbar(TEMPERATURES, means, yerr=deviations, fmt="o-", capsize=3,
                label="Mean |m| ± sample standard deviation")
    ax.axvline(2 / np.log(1 + np.sqrt(2)), color="#d97706", linestyle="--",
               label="Infinite-lattice critical temperature")
    ax.set(xlabel="Temperature (J = kB = 1)", ylabel="Absolute magnetization per spin",
           title="Magnetic ordering and the finite-size transition")
    ax.legend(fontsize=9)
    save(fig, directory, "ising_temperature.png")
    return {"temperatures": TEMPERATURES.tolist(), "mean_abs_m": means,
            "std_abs_m": deviations, "all_up_mean_abs_m": float(np.mean(np.abs(a[201:]))),
            "random_mean_abs_m": float(np.mean(np.abs(b[201:]))), "burn_in": 500,
            "sweeps_per_temperature": 5000}


def oscillator_study(directory):
    hits = [0.5, 0.7, 0.9, 1.1, 1.3]
    pilot = []
    for h in hits:
        _, rate, _ = run_oscillator(1, 3000, h, np.random.default_rng(SEED + int(h * 1000)))
        pilot.append(rate)
    h = hits[int(np.argmin(np.abs(np.array(pilot) - 0.5)))]
    print(f"Selected local hit size: {h}", flush=True)
    single, local, _ = run_oscillator(1, 200000, h, np.random.default_rng(SEED))
    single_result, rho_single, kept_single = summarize(single, 5000, 3200, 1)
    single_result["acceptance_local"] = local
    print("Single-slice result:", single_result, flush=True)
    both, local, shift = run_oscillator(1, 200000, h, np.random.default_rng(SEED + 2000), 1.0)
    both_result, rho_both, kept_both = summarize(both, 5000, 1600, 1)
    both_result.update(acceptance_local=local, acceptance_shift=shift)
    print("Combined-move result:", both_result, flush=True)

    fig, ax = plt.subplots()
    ax.plot(hits, pilot, "o-")
    ax.axhline(0.5, color="#d97706", linestyle="--")
    ax.set(xlabel="Local proposal half-width", ylabel="Acceptance fraction",
           title="Metropolis proposal tuning")
    save(fig, directory, "proposal_tuning.png")

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for ax, data, title in zip(axes, (single, both), ("Local moves", "Local + global moves")):
        ax.plot(data, linewidth=0.45)
        ax.axvline(5000, color="#d97706", linestyle="--")
        ax.set(ylabel="Path-averaged x²", title=title)
    axes[-1].set_xlabel("MCMC sweep")
    save(fig, directory, "oscillator_time_series.png")

    fig, ax = plt.subplots()
    ax.plot(rho_single, label="Local moves")
    ax.plot(rho_both, label="Local + global moves")
    ax.axhline(0, color="#303846", linestyle=":")
    ax.set(xlabel="Lag (sweeps)", ylabel="Normalized autocorrelation",
           title="Global shifts accelerate decorrelation")
    ax.legend()
    save(fig, directory, "autocorrelation.png")

    sizes = np.array([20, 50, 100, 200, 400, 800, 1600, 3200, 6400])
    fig, ax = plt.subplots()
    for data, result, label in [(kept_single, single_result, "Local"),
                                (kept_both, both_result, "Local + global")]:
        ax.semilogx(sizes, [blocking_error(data, b) for b in sizes], "o-", label=label)
        ax.axhline(result["naive_error"], linestyle=":", alpha=0.6)
    ax.set(xlabel="Block size (sweeps)", ylabel="Estimated standard error",
           title="Blocking analysis of correlated samples")
    ax.legend()
    save(fig, directory, "blocking.png")

    beta_rows = []
    for i, beta in enumerate(BETAS):
        chain, local, shift = run_oscillator(beta, 100000, h, np.random.default_rng(SEED + 3000 + i), 1.0)
        result, _, _ = summarize(chain, 5000, 1600, beta)
        result.update(acceptance_local=local, acceptance_shift=shift)
        beta_rows.append(result)
        print(f"beta={beta}: mean={result['mean_x2']:.6f}, error={result['blocking_error']:.6f}", flush=True)

    fig, ax = plt.subplots()
    beta_grid = np.linspace(0.5, 4, 200)
    ax.plot(beta_grid, continuum_x2(beta_grid), color="#126782", label="Continuum theory")
    ax.errorbar(BETAS, [row["mean_x2"] for row in beta_rows],
                yerr=[row["blocking_error"] for row in beta_rows], fmt="o",
                color="#d97706", capsize=4, label="MCMC ± blocking error")
    ax.set(xlabel="Inverse temperature β", ylabel="Mean squared position",
           title="Thermal quantum oscillator")
    ax.legend()
    save(fig, directory, "oscillator_temperature.png")
    return {"hit_sizes": hits, "pilot_acceptance": pilot, "h": h,
            "single_slice": single_result, "combined_moves": both_result,
            "beta_sweep": beta_rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--section", choices=["all", "ising", "oscillator"], default="all")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.figsize": (8, 4.5), "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.2,
                         "axes.prop_cycle": plt.cycler(color=["#126782", "#d97706", "#303846"])})
    results = {"seed": SEED}
    if args.section in ("all", "ising"):
        results["ising"] = ising_study(args.output_dir)
    if args.section in ("all", "oscillator"):
        results["oscillator"] = oscillator_study(args.output_dir)
    with (args.output_dir / "results.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    print(f"Results written to {args.output_dir}")


if __name__ == "__main__":
    main()
