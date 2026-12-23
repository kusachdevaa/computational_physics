# Quantum Tunneling in a Double-Well Potential

**Kush Sachdeva | University of California, San Diego**

A computational investigation of quantum tunneling in a symmetric quartic double-well potential. The project compares real-time path-integral propagation, finite-difference eigenstate evolution, and local harmonic approximations, with numerical convergence checks and an energy-gap parameter study.

![Time evolution of the mean position](example_results/gaussian_tunneling.png)

## Physical model

In dimensionless units with $m=\hbar=1$, the potential is

$$V(x)=\alpha x^4-2x^2+\frac{1}{\alpha}.$$

The potential has two minima at $x=\pm 1/\sqrt{\alpha}$ and a central barrier of height $1/\alpha$. Near either minimum, the potential is approximately harmonic, with angular frequency $\omega=2\sqrt{2}$.

| Parameter | Value |
| --- | ---: |
| Potential coefficient, α | 0.3892 |
| Spatial domain | [-4, 4] |
| Spatial grid points | 601 |
| Grid spacing | 8/600 |
| Time step | π/128 |
| Localized Gaussian evolution | 4,096 time steps |
| Parameter sweep | α = 0.30, 0.35, 0.40, 0.45, 0.50 |

## Computational methods

### 1. Midpoint path-integral propagation

The initial wavefunction is a Gaussian centered in the right well:

$$\psi_+(x)=\left(\frac{\omega}{\pi}\right)^{1/4}\exp\left[-\frac{\omega}{2}(x-x_{\min})^2\right].$$

For each pair of initial and final positions, evaluate the short-time midpoint kernel:

$$\widetilde K(x_b,\epsilon;x_a,0)=\exp\left[i\left(\frac{(x_b-x_a)^2}{2\epsilon}-\epsilon V\left(\frac{x_a+x_b}{2}\right)\right)\right].$$

The resulting complex matrix has 601 rows and columns. Propagate the wavefunction using matrix-vector multiplication and normalize after each step because the position-independent kernel prefactor is omitted:

$$\boldsymbol\psi(t+\epsilon)\approx\Delta x\,\widetilde K\boldsymbol\psi(t),\qquad \psi\leftarrow\frac{\psi}{\sqrt{\Delta x\sum_i|\psi_i|^2}}.$$

The mean position is calculated using the discrete expectation value

$$\langle x\rangle(t)\approx\Delta x\sum_i x_i|\psi(x_i,t)|^2.$$

The tunneling time is measured from the first major leftward minimum of the mean-position trajectory, not its first zero crossing.

### 2. Finite-difference eigenstates

Discretize the Hamiltonian operator

$$\hat H=-\frac{1}{2}\frac{\partial^2}{\partial x^2}+V(x)$$

using a centered three-point stencil. The tridiagonal matrix has entries

$$H_{ii}=\frac{1}{\Delta x^2}+V(x_i),\qquad H_{i,i+1}=H_{i+1,i}=-\frac{1}{2\Delta x^2}.$$

Use SciPy's sparse shift-invert eigensolver to calculate the two lowest eigenvalues and normalized eigenfunctions.

![Potential and eigenfunctions](example_results/eigenstates.png)

### 3. Harmonic approximation

Construct symmetric and antisymmetric combinations of local Gaussian states:

$$\psi_S=\frac{\psi_++\psi_-}{\sqrt{2}},\qquad \psi_A=\frac{\psi_+-\psi_-}{\sqrt{2}}.$$

Calculate approximate energies using the Rayleigh quotient, retaining the normalization denominator:

$$E_{S,A}=\frac{\langle\psi_{S,A}|\hat H|\psi_{S,A}\rangle}{\langle\psi_{S,A}|\psi_{S,A}\rangle}.$$

![Numerical and harmonic ground-state comparison](example_results/harmonic_approximation.png)

### 4. Two-state evolution

Start with a right-localized superposition of the numerical ground and first excited states:

$$\psi(x,t)=\frac{e^{-iE_0t}\phi_0(x)+e^{-iE_1t}\phi_1(x)}{\sqrt{2}}.$$

By symmetry, the diagonal position matrix elements vanish, giving

$$\langle x\rangle(t)=x_{01}\cos(\Delta E\,t),\qquad \Delta E=E_1-E_0,$$

where $x_{01}=\langle\phi_0|x|\phi_1\rangle$. The two-state tunneling time is $\pi/\Delta E$. Compare this evolution with the midpoint path integral using exactly the same initial state.

![Comparison of time evolution methods](example_results/method_comparison.png)

![Comparison of probability densities at three times](example_results/density_comparison.png)

## Results

| Quantity | Numerical result |
| --- | ---: |
| Ground-state energy | 1.24385538 |
| First excited-state energy | 1.34504608 |
| Energy gap | 0.10119070 |
| Localized Gaussian tunneling time | 28.20070 |
| Mean position at that minimum | -1.51212 |
| Two-state predicted tunneling time | 31.04626 |
| Maximum position difference between methods | 0.04670 |
| Harmonic approximation energy gap | 0.01224388 |

The two numerical propagation methods produce similar mean-position trajectories. Their nonzero discrepancy reflects numerical approximation rather than a difference in the initial state. The local harmonic approximation underestimates the energy gap by approximately 87.9%, illustrating why the energy splitting is especially sensitive to the wavefunction in the barrier region.

### Grid convergence

| Grid | Energy gap | Change from original |
| --- | ---: | ---: |
| [-4, 4], 601 points | 0.1011907043 | — |
| [-4, 4], 1201 points | 0.1011950723 | +4.37 × 10⁻⁶ |
| [-6, 6], 901 points | 0.1011907043 | -1.56 × 10⁻¹¹ |

For these grids, the energy gap is more sensitive to spatial resolution than to domain size. The benchmark eigenvalues at α = 0.4 and 0.6 differ from the reference values used in the original calculation by less than 4.4 × 10⁻⁵ in energy.

### Tunneling-time scaling

Repeat the Gaussian path-integral simulation for five values of α. The predicted time decreases as the energy gap increases.

| α | Energy gap | Measured time | Two-state prediction | Initial two-state fraction |
| ---: | ---: | ---: | ---: | ---: |
| 0.30 | 0.029872 | 100.040 | 105.168 | 95.38% |
| 0.35 | 0.064656 | 48.400 | 48.589 | 94.20% |
| 0.40 | 0.112427 | 28.152 | 27.943 | 93.04% |
| 0.45 | 0.169294 | 17.745 | 18.557 | 92.05% |
| 0.50 | 0.231199 | 13.524 | 13.588 | 91.31% |

![Tunneling time versus energy gap](example_results/tunneling_scaling.png)

![Fast fluctuations and slow tunneling during the parameter sweep](example_results/higher_state_effects.png)

The Gaussian contains higher-energy components in addition to the two lowest eigenstates. Higher-state contributions can produce faster fluctuations, while finite-step propagation error and uncertainty in identifying the major minimum can also affect measured tunneling times. The two-state overlap alone does not predict the magnitude of the time error.

## Run locally

Python 3.10 or later:

```bash
python -m pip install -r requirements.txt
python double_well.py
```

Skip the five-parameter sweep for a shorter run:

```bash
python double_well.py --skip-sweep
```

Run the regression tests:

```bash
python -m unittest -v
```

Generated plots and numerical data are saved in the `results/` directory.

## Repository structure

```text
double_well.py          Simulation, eigenstates, and plotting
test_double_well.py     Numerical regression tests
requirements.txt       Python dependencies
.gitignore             Local and generated file exclusions
example_results/       Precomputed plots and numerical results
```

## Reference

K. Banerjee and S. P. Bhatnagar, "Two-well oscillator," Physical Review D 18, 4767 (1978), Table I (benchmark values as transcribed in the original project).
