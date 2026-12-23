# Quantum Harmonic Oscillator — Real-Time Path Integral Simulation

**Kush Sachdeva | UC San Diego | PHYS 142/242: Computational Physics — Stochastic Methods and Path Integrals**

A numerical study of the real-time evolution of a Gaussian quantum wavefunction in a one-dimensional harmonic potential. The simulation uses the harmonic oscillator propagator to evolve complex probability amplitudes, compute physical observables, and compare numerical predictions with the analytical solution.

This repository is a cleaned, reproducible version of my Assignment 1 code. The original A–D autograded code submission received **20/20**. The refactored version retains the numerical method and adds analytical validation and regression tests. The optional bonus study is not included.

![Mean position compared with the analytical solution](example_results/mean_position.png)

## Physical model

In natural oscillator units, the particle has mass, angular frequency, and reduced Planck constant equal to one:

$$m=\omega=\hbar=1,\qquad V(x)=\frac{x^2}{2},\qquad T_0=2\pi.$$

The initial state is a normalized Gaussian with zero average momentum:

$$\Psi(x,0)=\left(\frac{\alpha}{\pi}\right)^{1/4}\exp\left[-\frac{\alpha}{2}(x-x_{\mathrm{start}})^2\right].$$

| Simulation parameter | Value |
| --- | ---: |
| Spatial domain | [-4, 4] |
| Spatial intervals / grid points | 600 / 601 |
| Grid spacing | 8/600 |
| Time step | 2π/128 |
| Time steps / stored states | 128 / 129 |
| Gaussian width parameter, α | 2 |
| Initial mean position | 0.730 |

## Numerical method

The exact harmonic oscillator propagator for a short time interval is

$$K(x_b,\epsilon;x_a,0)=\sqrt{\frac{1}{2\pi i\sin\epsilon}}\exp\left[\frac{i}{2\sin\epsilon}\left((x_a^2+x_b^2)\cos\epsilon-2x_ax_b\right)\right].$$

1. Discretize the spatial domain into 601 points and evaluate the complex-valued propagator matrix. Rows represent final positions; columns represent initial positions.
2. Compose the eight-step propagator using matrix multiplication and the spatial integration weights:

   $$K_{8\epsilon}\approx(\Delta x)^7K_\epsilon^8.$$

3. Propagate the initial wavefunction by replacing the continuous spatial integral with a discrete sum:

   $$\boldsymbol{\psi}_{n+1}\approx\Delta x\,K_\epsilon\boldsymbol{\psi}_n.$$

4. Compute the probability density and physical observables at every time step. The kinetic energy is calculated using a finite-difference estimate of the spatial derivative:

   $$P_t(x)=|\Psi(x,t)|^2$$

   $$\langle x\rangle=\int xP_t(x)\,dx,\qquad \langle V\rangle=\int\frac{x^2}{2}P_t(x)\,dx$$

   $$\langle K\rangle=\frac{1}{2}\int\left|\frac{\partial\Psi}{\partial x}\right|^2dx,\qquad \langle E\rangle=\langle K\rangle+\langle V\rangle.$$

5. Visualize the position, energy, and wavefunction evolution. The state is not renormalized during propagation, allowing probability conservation to be monitored directly.

The short-time kernel is analytical; the numerical error comes from the finite spatial domain, numerical quadrature, and finite-difference energy calculation.

## Results and validation

The numerical mean position follows the expected classical trajectory,

$$\langle x\rangle=x_{\mathrm{start}}\cos t.$$

Kinetic and potential energy oscillate, while the total energy remains close to its theoretical value of 0.89145 in oscillator units.

![Kinetic, potential, and total energy](example_results/energy.png)

Because the initial Gaussian is not a ground-state-width Gaussian, its width also oscillates during evolution.

![Wavefunction magnitude at nine selected times](example_results/wavefunction_snapshots.png)

[View the full wavefunction animation (GIF)](example_results/wavefunction.gif)

The following errors were measured for this refactored implementation against the exact infinite-domain solution:

| Quantity | Maximum error |
| --- | ---: |
| Mean position | 7.02 × 10⁻⁴ |
| Potential energy | 5.08 × 10⁻³ |
| Kinetic energy | 3.87 × 10⁻³ |
| Total energy | 2.70 × 10⁻³ |
| Probability norm relative to 1 | 4.96 × 10⁻⁴ |
| Snapshot probability density (relative to reference peak) | 1.31% |

Regression tests compare the vectorized kernel with the original nested-loop implementation and check the numerical observables against the original grading tolerances. This is a new local verification, not an official regrade.

## Run locally

Requires Python 3.10 or later. From the repository folder:

```bash
python -m pip install -r requirements.txt
python harmonic_oscillator.py
```

The program creates a `results/` directory containing the three plots, an animated GIF with 129 frames, and a JSON file with the numerical results. For a quicker run without the animation:

```bash
python harmonic_oscillator.py --skip-animation
```

To run the tests:

```bash
python -m unittest -v
```

## Repository structure

```text
harmonic_oscillator.py          Simulation and visualization
test_harmonic_oscillator.py     Regression and analytical tests
requirements.txt               Python dependencies
.gitignore                     Local and generated file exclusions
example_results/                Precomputed outputs from the cleaned code
    mean_position.png
    energy.png
    wavefunction_snapshots.png
    wavefunction.gif
    results.json
```

## Skills demonstrated

- Scientific programming with Python and NumPy
- Complex-valued matrix operations and quantum propagators
- Numerical integration and finite differences
- Analytical benchmarking and numerical error analysis
- Scientific visualization and animation with Matplotlib

## Academic context

This project was developed for UC San Diego's PHYS 142/242 course. The public-facing version was organized and documented with AI-assisted refactoring and independently executed numerical checks. Course materials and personal student identifiers are excluded. The code is intended as a portfolio demonstration of numerical quantum dynamics, not clinical dose calculation software.
