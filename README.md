# Project 3, FYS-STK3155: option pricing as a heat equation

**Authors:**
 - Albert Sjåvåg
 - Teodor Aursnes
 - Jørgen S. Florholmen

 (University of Oslo, autumn 2026)

We price a European call option by transforming the Black–Scholes equation to the heat
equation and solving it with an explicit finite-difference scheme and three neural networks:
a naive trial network, a kink-free trial network (the kink in the payoff subtracted
analytically) and a physics-informed neural network (PINN). All errors are measured against
the Black–Scholes formula. The networks are written in JAX, and all derivatives of the
networks are computed with automatic differentiation.

<p align="center">
  <img src="Code/figures/exact_solution.png" width="500" alt="The exact Black–Scholes price over stock price and time to expiry">
</p>

The report is in `report/`.

## Installation

```bash
pip install -r requirements.txt
```

## Structure

All code is in `Code/`, and every command below is run from there.

```
Code/src/          shared modules
Code/parts/        one script per analysis (folders follow the parts of the assignment)
Code/tests/        unit tests (pytest)
Code/results/      saved networks and scan results (.npz), read by the plot scripts
Code/outputs/      the printed output of every script
Code/figures/      all figures in the report (PNG)
Code/run_all.ipynb runs every script and the tests, and shows the figures
LLM_usage.md       declaration of LLM use, file by file
```

| Module | Content |
|---|---|
| `src/problems.py` | Parameters, the seed, the Black–Scholes formula, the change of variables, initial and boundary conditions, exact solutions |
| `src/finite_difference.py` | The explicit scheme (forward Euler in time, central differences in space) |
| `src/network.py` | Feed-forward network in JAX: layers, activations, number of parameters |
| `src/costs.py` | Autodiff derivatives, trial solutions (naive and kink-free), residual, trial and PINN costs |
| `src/training.py` | Training with validation, collocation points, saving and loading runs, grid search |
| `src/optimiser.py` | Plain gradient descent, momentum, RMSprop and Adam (from project 1) |
| `src/plotting.py` | Common figure settings and `save_fig` |

## Running

**Everything at once:** run all cells in `Code/run_all.ipynb`. The networks are already trained, so
the notebook runs every script that reads the saved networks and scans in `results/`, saves the printed
output in `outputs/`, shows each figure, and runs the tests at the end. The notebook is saved with all
output, so it can be read without running it. All random numbers are derived from one base seed,
`SEED = 2026` in `src/problems.py`, so the outputs can be reproduced; measured times vary between machines.

The training scripts, marked (training) below, take about nine hours in total on a laptop CPU and are
run one at a time.

**One script at a time:** every script is run as a module from `Code/`, with its output saved in
`outputs/` under the same name, for example

```bash
python -m parts.part_b.convergence | tee outputs/parts.part_b.convergence.txt
```

| Script | What it does | Figure |
|---|---|---|
| **Part A of the report: the PDE and the explicit scheme** | | |
| `parts/part_a/exact_solution.py` | The exact Black–Scholes price over stock price and time | `exact_solution.png` |
| `parts/part_b/boundaries.py` | The scheme with two right boundary conditions and three cut-offs L | – |
| `parts/part_b/profiles.py` | Error of the scheme against x for sin(πx) and Black–Scholes | `fd_profiles.png` |
| `parts/part_b/convergence.py` | Max error of the scheme against Δx | `fd_convergence.png` |
| **Part B: the networks against the scheme** | | |
| `parts/part_c/train.py` | Trains the three networks over five seeds (training) | – |
| `parts/part_c/kink_decomposition.py` | What the network must learn with the naive and the kink-free g | `kink_decomposition.png` |
| `parts/part_c/compare.py` | Errors of all methods at one week and one year, over x and time, and between grid points | `methods_error_x.png`, `error_vs_expiry.png`, `error_maps.png` |
| `parts/part_c/greeks.py` | Delta and Gamma one week before expiry | `greeks.png` |
| **Part C: tuning the networks** | | |
| `parts/part_d/architecture.py` | Layers × nodes × learning rate, three seeds (training) | – |
| `parts/part_d/architecture_plot.py` | The architecture scan | `architecture.png` |
| `parts/part_d/activations.py` | Activation functions (training) | – |
| `parts/part_d/activations_plot.py` | The activation scan | `activations.png` |
| `parts/part_d/depth.py` | Number of layers for the kink-free network (training) | – |
| `parts/part_d/depth_plot.py` | The depth scan | `depth.png` |
| `parts/part_d/collocation.py` | Number and placement of collocation points (training) | – |
| `parts/part_d/collocation_plot.py` | The collocation scan and the points near the kink | `collocation.png` |
| `parts/part_d/loss_weights.py` | Weight on the condition terms in the PINN cost (training) | – |
| `parts/part_d/loss_weights_plot.py` | The loss-weight scan | `loss_weights.png` |
| `parts/part_d/optimizer.py` | Four optimizers with their own learning rates (training, prints the result) | – |
| `parts/part_d/final_train.py` | Trains the final configurations and two controls over ten seeds (training) | – |
| `parts/part_d/final_test.py` | The one-time evaluation against the exact solution on the test grid | `tuning_vs_expiry.png` |

## Tests

```bash
python -m pytest -v
```

The 26 tests check the Black–Scholes price, the change of variables, the exact solutions, the
order-two convergence of the scheme on sin(πx), the kink-free trial function, the autodiff
derivatives, the trial network on sin(πx) and the seeds.

The use of LLMs is declared in `LLM_usage.md` and in the appendix of the report.
