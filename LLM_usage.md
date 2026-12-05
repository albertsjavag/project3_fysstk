# LLM usage declaration

This file and the appendix of the report give the same declaration. Update both whenever code is
written or changed with LLM help.

**Tool:** Claude Opus 5.5 (Anthropic), used in the Claude Code desktop app, November–December 2026.

**Levels:** 0 (none), 1 (debugging), 2 (snippet), 3 (skeleton), 4 (substantial).
We have read, tested and understood all the code we hand in.

**Planning and setup:** Claude explained the heat equation, PINNs and Black–Scholes to us and helped
us plan the experiments. Claude also set up the repository structure, `requirements.txt`, the README
and this table, and copied each row into the docstring at the top of the file it describes.

**Figures and comments:** Claude adjusted all figures to the column width and font sizes of the
report, and removed comments that only repeated the code. The computations and printed numbers are
unchanged.

## Code

| File | Level | What we did, and what Claude did |
|---|---|---|
| **Shared code** | | |
| `src/optimiser.py` | 0 | Our own code from project 1 (plain gradient descent, momentum, RMSprop and Adam). Claude changed `np.sqrt` to `jnp.sqrt` so it runs under `jax.jit`, and added parentheses around `g * g` in Adam so it rounds exactly as before. |
| `src/plotting.py` | 1 | Our own code from project 2 (figure settings and `save_fig`). Claude made the column figures narrower so the fonts keep their size in the report. |
| `src/network.py` | 1 | We copied `create_layers`, `network` and the activations from the week 43 lecture notebook, removed its fixed seed, and wrote `n_parameters`. Claude fixed the loop in `n_parameters`. |
| `src/problems.py` | 2 | We wrote `black_scholes_call`, the change of variables to heat form and back, and the initial and boundary conditions, and chose the parameters. Claude fixed two bugs (`u_to_price` and `bs_initial`), rewrote the conditions with `jnp` so the networks can use them, turned on double precision, added `ramp_heat`, the evaluation times and α, and wrote `bs_right_boundary` and `bs_exact` (level 3 for these two), which we checked against the payoff and the corner value. |
| `src/finite_difference.py` | 3 | We started from `fd_diffusion` in the week 42 notebook; the update line is unchanged. We decided to keep α fixed on all grids. Claude rewrote it to take the initial and boundary conditions as input and added the checks of the stability limit and the requested times. We checked it against the exact solutions. |
| `src/costs.py` | 3 | We wrote the first versions of `trial_solution`, `residual`, `hard_cost` and `pinn_cost` from the week 42 notebook, and copied `d_dxk` from the week 43 notebook. Claude fixed and completed them, and wrote the kink-free trial function and `pinn_terms`. We checked that the trial functions satisfy the conditions for untrained weights. |
| `src/training.py` | 3 | We wrote the functions that draw the collocation and validation points, and decided on the three point sets (collocation, validation, test). Claude adapted `train` from `adam_minimise` in the week 42 notebook, using our own `optimiser_step`, and wrote saving and loading, `kink_points`, `train_config` and `grid_search`. |
| `tests/test_implementation.py` | 4 | Claude wrote the 26 tests. Most of them are checks we had run by hand: the price at S = K, the change of variables both ways, convergence of the scheme on sin(πx) and the trial network on sin(πx). Claude added tests of the training code (saving and loading, seeds, `kink_points`, `grid_search`). All of them pass. |
| `run_all.ipynb` | 4 | We asked for one notebook that runs everything. Claude wrote it: one cell per script, using the saved networks. |
| **Part A** | | |
| `parts/part_a/exact_solution.py` | 3 | We wrote the grid over the domain and the price calculation with `black_scholes_call`. Claude fixed a syntax error and the loop over S, and made the surface plot. |
| `parts/part_b/boundaries.py` | 3 | We chose the two right boundary conditions and the cut-offs L to compare, and used the result to fix L = 1 and condition (b). Claude wrote the script, which prints the largest price error and where it occurs. |
| `parts/part_b/profiles.py` | 2 | We wrote the script (both test cases, the scheme runs, the errors and the plot) from Claude's plan with variable names and loop headers. Claude fixed bugs and set common axis limits. |
| `parts/part_b/convergence.py` | 3 | We wrote the setup, the loops over Δx and times, and the plot calls. Claude completed the error lines, the printed slopes, the slope-2 reference line and the kink-width markers, and changed the grids to Δx from 1/10 to 1/100 on our request. |
| **Part B** | | |
| `parts/part_c/train.py` | 4 | We chose the three networks, the number of iterations and five seeds. Claude wrote the training over seeds and the saving to `results/`. |
| `parts/part_c/compare.py` | 3 | We wrote the script from a detailed recipe from Claude, with variable names and loop headers. We chose to include the kink-free scheme for a fair comparison. Claude fixed and completed it: the network definitions, the RMSE and price errors, the scheme's error block, the price at S = 103.7 between grid points, the printed tables and the three figures. |
| `parts/part_c/kink_decomposition.py` | 4 | Written by Claude after we discussed why the naive network fails at the strike. It shows what the network must learn with each choice of g, and we use it to explain the results in Part B. |
| `parts/part_c/greeks.py` | 3 | We chose to compare Delta and Gamma one week before expiry and wrote the imports and setup from Claude's recipe. Claude gave us `net_greeks` (autodiff with `jax.grad`) and wrote the exact and finite-difference Greeks, the table and the figure. We checked the exact Delta and Gamma at S = K. |
| **Part C** | | |
| `parts/part_d/architecture.py`, `architecture_plot.py` | 3 | Claude adapted it from `GridSearch_FFNN_reg` in the example report's code. After a first run we widened the grid to 1–5 layers and learning rates from 3e-3 to 1e-1. Claude made the 3D plot and the printout of the best configurations, and set the script to run both networks. |
| `parts/part_d/activations.py` | 2 | We wrote it from our project 2 script `activation_depth.py` and chose the activations to test. Claude gave us the loop over activations and seeds, which reads the best architecture from the architecture scan. |
| `parts/part_d/activations_plot.py` | 4 | Claude wrote it from our scan results. We decided to show ReLU hatched, as unreliable. |
| `parts/part_d/depth.py`, `depth_plot.py` | 1 | Written by us: the depth scan for the kink-free network and its figure. Claude only set the activation to the one we chose. |
| `parts/part_d/collocation.py`, `collocation_plot.py` | 3 | The question (more points near the kink) and the figure of the points were ours. Claude wrote the scan, following our `activations.py`, and the plot. |
| `parts/part_d/loss_weights.py`, `loss_weights_plot.py` | 2 | We wrote both scripts from Claude's recipe, with some code lines given as snippets, following the loss-weight study in the week 43 notebook: the PINN at five weights, the three cost terms and the figure. Claude fixed the file names. |
| `parts/part_d/optimizer.py` | 3 | Claude wrote it, following our `activations.py`. After the first run we saw that the best rates lay at the edge of the grids, and Claude widened them. |
| `parts/part_d/final_train.py` | 3 | We chose the final configurations from our scans and the two controls (ReLU and the naive network). Claude wrote the script that trains them over ten seeds. |
| `parts/part_d/final_test.py` | 3 | Claude wrote it from our `compare.py`. We decided to use the test grid only once, here. It gives mean ± std over seeds and the figure before and after tuning. |
