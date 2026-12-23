# Monte Carlo Methods in Statistical and Quantum Physics

**Kush Sachdeva | University of California, San Diego**

A numerical investigation of statistical mechanics and finite-temperature quantum mechanics using Markov chain Monte Carlo (MCMC). Two systems are studied: the two-dimensional Ising model and the quantum harmonic oscillator in imaginary time. The simulations emphasize Metropolis sampling, equilibration, autocorrelation, and uncertainty estimation.

## 1. Two-dimensional Ising model

The square-lattice Ising model consists of spins $\sigma_i\in\{-1,+1\}$ with nearest-neighbor interactions and no external magnetic field:

$$E(\boldsymbol\sigma)=-J\sum_{\langle i,j\rangle}\sigma_i\sigma_j.$$

With $J=k_B=1$, a proposed single-spin flip changes the energy by

$$\Delta E=2\sigma_i\sum_{j\in\mathrm{neighbors}(i)}\sigma_j.$$

Accept the proposal with Metropolis probability

$$p_{\mathrm{accept}}=\min(1,e^{-\Delta E/T}).$$

One sweep consists of 400 random-site flip attempts with replacement. Periodic boundary conditions preserve four nearest neighbors for every spin.

| Parameter | Value |
| --- | --- |
| Lattice | 20 × 20 |
| Spins | 400 |
| Sweeps per chain | 5,000 |
| Temperature range | 1.0 to 4.0, increments of 0.2 |
| Burn-in | 200 sweeps for initialization comparison; 500 for temperature sweep |
| Random seed | 12345 (independent derived streams) |

The magnetization per spin is

$$m=\frac{1}{400}\sum_i\sigma_i.$$

Ordered and randomly initialized chains are compared at $T=2$ to assess equilibration. After burn-in, the temperature study records the mean and sample standard deviation of $|m|$.

![Magnetization equilibration](example_results/ising_equilibration.png)

![Temperature dependence of magnetization](example_results/ising_temperature.png)

At low temperature, the lattice is strongly ordered; magnetization decreases as temperature rises. The theoretical infinite-lattice critical temperature is

$$T_c=\frac{2}{\ln(1+\sqrt{2})}\approx 2.269.$$

The finite lattice produces a rounded transition. Critical slowing down and correlated samples limit the precision of estimates near this region. The plotted Ising error bars are sample standard deviations, not standard errors of the mean.

## 2. Imaginary-time path-integral Monte Carlo

For the harmonic oscillator with $m=\hbar=\omega=1$, the Euclidean action of a closed discretized path is

$$S_E=\sum_{i=0}^{N-1}\left[\frac{(x_{i+1}-x_i)^2}{2\Delta\tau}+\frac{\Delta\tau}{2}x_i^2\right],\qquad x_N=x_0.$$

The Boltzmann weight of a path is proportional to $e^{-S_E}$. The imaginary-time interval has length $\beta=N\Delta\tau$, where $\beta$ is inverse temperature and $\Delta\tau=0.1$.

### Metropolis updates

- **Local move:** Select an imaginary-time slice and propose $x_i\to x_i+u$, with $u$ uniform on $[-h,h]$. Only two kinetic links and one potential term change.
- **Global move:** Shift every position by a common displacement $d$. The kinetic terms are unchanged, so

  $$\Delta S_E=\Delta\tau\left(d\sum_i x_i+\frac{N d^2}{2}\right).$$

- Accept either move with probability $\min(1,e^{-\Delta S_E})$.

Each sweep attempts all local updates in random order. The combined-move simulation also attempts one global shift per sweep. The observable is the average squared position along the path,

$$A=\frac{1}{N}\sum_{i=0}^{N-1}x_i^2.$$

| Parameter | Value |
| --- | --- |
| Reference inverse temperature | β = 1 |
| Imaginary-time spacing | 0.1 |
| Slices at β = 1 | 10 |
| Local proposal half-width | 0.7 (selected by pilot acceptance study) |
| Global proposal half-width | 1.0 |
| Main simulation | 200,000 sweeps per method |
| Burn-in | 5,000 sweeps |
| Temperature study | β = 0.5, 1, 2, 4; 100,000 sweeps each |

![Proposal tuning](example_results/proposal_tuning.png)

![Mean squared position time series](example_results/oscillator_time_series.png)

### Autocorrelation and uncertainty

Successive MCMC observations are correlated. The normalized autocorrelation $\rho(t)$ is computed using a zero-padded fast Fourier transform. The integrated autocorrelation time uses the convention

$$\tau_{\mathrm{int}}=1+2\sum_{t=1}^{t_{\mathrm{cutoff}}}\rho(t),\qquad K_{\mathrm{eff}}\approx\frac{K}{\tau_{\mathrm{int}}}.$$

The cutoff is estimated using a self-consistent window (lag at least five times the running integrated time, subject to the maximum lag). Blocking divides the retained data into nonoverlapping blocks; the estimated standard error is the sample standard deviation of block means divided by the square root of the number of blocks. Comparing multiple block sizes helps assess whether correlation is adequately accounted for.

![Autocorrelation comparison](example_results/autocorrelation.png)

![Blocking uncertainty](example_results/blocking.png)

### Analytical validation

The continuum finite-temperature oscillator has the exact expectation value

$$\langle x^2\rangle_\beta=\frac{1}{2}\coth\left(\frac{\beta}{2}\right).$$

The finite-spacing Gaussian path action also has a closed-form covariance, obtained by diagonalizing its cyclic quadratic form. The implementation reports both reference values to distinguish sampling uncertainty from imaginary-time discretization error.

| Method (β = 1) | Mean squared position | Blocking error | Naive error | Integrated autocorrelation |
| --- | ---: | ---: | ---: | ---: |
| Local moves | 1.170751 | 0.068511 | 0.003426 | 388.10 |
| Local + global moves | 1.073062 | 0.009080 | 0.003192 | 10.25 |

The continuum prediction at β = 1 is 1.081977, and the finite-spacing prediction is 1.081010. Adding global shifts reduces the estimated autocorrelation time by about 37.9 times and increases the effective sample count from approximately 502 to 19033. The local-only naive error substantially underestimates uncertainty.

| β | MCMC mean | Blocking error | Continuum reference |
| ---: | ---: | ---: | ---: |
| 0.5 | 2.007582 | 0.034100 | 2.041494 |
| 1.0 | 1.086806 | 0.013300 | 1.081977 |
| 2.0 | 0.656086 | 0.006544 | 0.656518 |
| 4.0 | 0.517114 | 0.004914 | 0.518657 |

![Mean squared position against inverse temperature](example_results/oscillator_temperature.png)

## Reproduce the simulations

Requires Python 3.10 or later. From this project folder:

```bash
python -m pip install -r requirements.txt
python monte_carlo.py
```

The full run includes tens of millions of spin updates and millions of path updates; runtime depends on the computer. To run only one system:

```bash
python monte_carlo.py --section ising
python monte_carlo.py --section oscillator
```

For deterministic reruns use the supplied seed and unchanged simulation settings. The Ising implementation batches random proposals for speed, so individual seeded trajectories differ from an implementation that draws random numbers at each update. The Metropolis rule and sampling design are unchanged.

Run numerical consistency tests:

```bash
python -m unittest -v
```

## Repository structure

```text
monte_carlo.py          Simulations, diagnostics, and visualization
test_monte_carlo.py     Tests of transition rules and statistical calculations
requirements.txt       Python dependencies
.gitignore             Local and generated file exclusions
example_results/       Precomputed plots and numerical summaries
```

## Technical skills

- Markov chain Monte Carlo and Metropolis sampling
- Statistical mechanics and imaginary-time quantum path integrals
- Random-number streams and reproducible simulation
- FFT-based autocorrelation estimation
- Blocking analysis and statistical error estimation
- Numerical comparison with analytical solutions
