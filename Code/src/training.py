"""
Training with validation, collocation and validation points, saving and loading runs, and the grid
search.

LLM-assisted
------------
Tool: Claude Opus 5.5 (Anthropic, November–December 2026)
Level: 3 - Skeleton
Role: We wrote the functions that draw the collocation and validation points, and decided on the three point
sets (collocation, validation, test). Claude adapted train from adam_minimise in the week 42 notebook, using
our own optimiser_step, and wrote saving and loading, kink_points, train_config and grid_search.
"""

import time
from pathlib import Path

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from src.optimiser import optimiser_step

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

def interior_points(n, x_min, x_max, rng):
    x = rng.uniform(x_min, x_max, n)
    s = rng.uniform(0, 1, n)
    return jnp.asarray(np.column_stack([x, s]))

def initial_points(n, x_min, x_max):
    x = np.linspace(x_min, x_max, n)
    s = np.zeros(n)
    return jnp.asarray(np.column_stack([x, s]))

def boundary_points(n, x_edge):
    x = np.full(n, x_edge)
    s = np.linspace(0, 1, n)
    return jnp.asarray(np.column_stack([x, s]))


def train(cost_fn, params, n_iter=2000, learning_rate=1e-2, every=50, validation_fn=None, optimizer="adam"):
    # Training loop from adam_minimise (week42monday, cell 26), with optimiser_step from our projects 1 and 2.
    # With validation_fn, the parameters with the lowest validation value are returned, else the last ones.
    leaves, treedef = jax.tree_util.tree_flatten(params)       # optimiser_step updates one array at a time

    @jax.jit
    def step(params, states, it):
        cost, grad = jax.value_and_grad(cost_fn)(params)
        updated = [optimiser_step(optimizer, theta, g, state, it, learning_rate)
                   for theta, g, state in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(grad), states)]
        params = jax.tree_util.tree_unflatten(treedef, [theta for theta, _ in updated])
        return params, [state for _, state in updated], cost

    # All running quantities start at zero, so the state keeps its structure and step is compiled only once.
    states = [{"v": jnp.zeros_like(theta), "m": jnp.zeros_like(theta), "r": jnp.zeros_like(theta)} for theta in leaves]

    # The first calls compile; timed on their own, so the training time below is training only.
    t0 = time.perf_counter()
    jax.block_until_ready(step(params, states, 1.0))
    if validation_fn is not None:
        jax.block_until_ready(validation_fn(params))
    compile_time = time.perf_counter() - t0

    history = []
    best_params, best_validation = params, np.inf
    t0 = time.perf_counter()
    for it in range(1, n_iter + 1):
        params, states, cost = step(params, states, float(it))
        if it == 1 or it % every == 0 or it == n_iter:
            row = [it, float(cost)]
            if validation_fn is not None:
                row.append(float(validation_fn(params)))
                if row[-1] < best_validation:
                    best_params, best_validation = params, row[-1]
            history.append(row)
    jax.block_until_ready(params)
    timing = {"compile": compile_time, "train": time.perf_counter() - t0, "steps": n_iter}

    if validation_fn is None:
        best_params = params
    return best_params, np.array(history), timing


# --- Saving and loading a trained network ---

def save_run(name, layers, history, timing):
    # One .npz file in Code/results/ with the weights (W0, b0, W1, b1, ...), the history and the timing.
    RESULTS_DIR.mkdir(exist_ok=True)
    weights = {}
    for i, (W, b) in enumerate(layers):
        weights[f"W{i}"], weights[f"b{i}"] = np.asarray(W), np.asarray(b)
    np.savez(RESULTS_DIR / f"{name}.npz", history=history, **weights,
             compile=timing["compile"], train=timing["train"], steps=timing["steps"])


def load_run(name):
    stored = np.load(RESULTS_DIR / f"{name}.npz")
    n_layers = sum(key.startswith("W") for key in stored.files)
    layers = [(jnp.asarray(stored[f"W{i}"]), jnp.asarray(stored[f"b{i}"])) for i in range(n_layers)]
    timing = {"compile": float(stored["compile"]), "train": float(stored["train"]), "steps": int(stored["steps"])}
    return layers, stored["history"], timing


# --- One training run on the Black-Scholes problem, for the scans in part d ---

def kink_points(n, x_min, x_max, rng):
    # Half of the points uniform in the domain, half close to the kink: |x| < 0.2 and the first tenth of the time.
    n_near = n // 2
    near = np.column_stack([rng.uniform(-0.2, 0.2, n_near), rng.uniform(0, 0.1, n_near)])
    return jnp.vstack([interior_points(n - n_near, x_min, x_max, rng), jnp.asarray(near)])


def train_config(method, seed_offset=0, sizes=(2, 30, 30, 1), activation="tanh", learning_rate=1e-2, n_iter=None,
                 n_col=1000, placement="uniform", w_initial=100.0, w_boundary=100.0, optimizer="adam", name=None):
    # method: "naive" or "kink_free" (hard-coded trial networks) or "pinn". Weights are drawn with seed
    # SEED + seed_offset and the collocation points with SEED + 100 + seed_offset, so each source can be
    # varied on its own; the validation points (SEED + 200) are the same for every run.
    from src.problems import SEED, L, tau_max, bs_initial, bs_left_boundary, bs_right_boundary
    from src.network import create_layers, to_jax, network, n_parameters
    from src.costs import trial_solution, kink_free_trial_solution, hard_cost, pinn_cost

    if n_iter is None:
        n_iter = 20000 if method == "pinn" else 6000
    rng_points = np.random.default_rng(SEED + 100 + seed_offset)
    if placement == "uniform":
        X_col = interior_points(n_col, -L, L, rng_points)
    else:
        X_col = kink_points(n_col, -L, L, rng_points)
    X_val = interior_points(500, -L, L, np.random.default_rng(SEED + 200))
    layers = to_jax(create_layers(list(sizes), np.random.default_rng(SEED + seed_offset), activation))

    if method == "pinn":
        X_initial = initial_points(200, -L, L)
        X_left, X_right = boundary_points(100, -L), boundary_points(100, L)

        def cost(p, X_interior, w0, wb):
            return pinn_cost(p, X_interior, X_initial, X_left, X_right, bs_initial, bs_left_boundary,
                             bs_right_boundary, tau_max, w0, wb, activation)

        cost_fn = lambda p: cost(p, X_col, w_initial, w_boundary)
        # Validation without the weights, so runs with different weights can be compared on the same scale.
        validation_fn = jax.jit(lambda p: cost(p, X_val, 1.0, 1.0))
    else:
        if method == "naive":
            u = lambda p, X: trial_solution(p, X, bs_initial, bs_right_boundary, -L, L, tau_max, activation)
        else:
            u = lambda p, X: kink_free_trial_solution(p, X, bs_initial, bs_left_boundary, bs_right_boundary,
                                                      -L, L, tau_max, activation)
        cost_fn = lambda p: hard_cost(u, p, X_col, tau_max)
        validation_fn = jax.jit(lambda p: hard_cost(u, p, X_val, tau_max))

    params, history, timing = train(cost_fn, layers, n_iter=n_iter, learning_rate=learning_rate,
                                    validation_fn=validation_fn, optimizer=optimizer)
    if name is not None:
        save_run(name, params, history, timing)
    # A diverged run gives NaN; count it as infinitely bad, or np.argmin would pick it as the best.
    validation = np.where(np.isnan(history[:, 2]), np.inf, history[:, 2]).min()
    return {"params": params, "history": history, "timing": timing, "validation": float(validation),
            "n_parameters": n_parameters(params)}


def grid_search(method, layers, nodes, learning_rates, n_seeds, **kwargs):
    # Validation cost and training time for every layers x nodes x learning rate, over n_seeds seeds.
    # Adapted from GridSearch_FFNN_reg in the example report's code (D. Haas, FYS-STK4155 project 3).
    validation = np.zeros((len(layers), len(nodes), len(learning_rates), n_seeds))
    train_time = np.zeros_like(validation)
    for a, n_layers in enumerate(layers):
        for b, n_nodes in enumerate(nodes):
            sizes = (2,) + (n_nodes,) * n_layers + (1,)          # e.g. 2 layers of 30: (2, 30, 30, 1)
            for c, learning_rate in enumerate(learning_rates):
                for i in range(n_seeds):
                    run = train_config(method, seed_offset=i, sizes=sizes, learning_rate=learning_rate, **kwargs)
                    validation[a, b, c, i] = run["validation"]
                    train_time[a, b, c, i] = run["timing"]["train"]
    return validation, train_time
