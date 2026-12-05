"""
Plain gradient descent, momentum, RMSprop and Adam from project 1. They update one parameter array at a
time, so optimiser_step is called once for every W and every b, each with its own state.

LLM-assisted
------------
Tool: Claude Opus 5.5 (Anthropic, November–December 2026)
Level: 0 - None
Role: Our own code from project 1 (plain gradient descent, momentum, RMSprop and Adam). Claude changed
np.sqrt to jnp.sqrt so it runs under jax.jit, and added parentheses around g * g in Adam so it rounds
exactly as before.
"""

import numpy as np
import jax.numpy as jnp    # jnp.sqrt instead of np.sqrt, so the update can run inside jax.jit


def optimiser_step(method, theta, g, state, t, gamma, beta=0.9, rho=0.99,
                    beta1=0.9, beta2=0.999, eps=1e-8):
    """One update of theta from the gradient g at step t = 1, 2, ...; state carries the running quantities.

    From the week 38 exercises, following optimiser_step in the section
    Implementations of Chapter 4 in the lecture notes.
    """
    if method == "plain":                                    # Eq. (4.10)
        return theta - gamma * g, state
    if method == "momentum":                                 # Eq. (4.28)
        state["v"] = v = beta * state.get("v", 0.0) + gamma * g
        return theta - v, state
    if method == "adagrad":                                  # Eqs. (4.42) and (4.45)
        state["r"] = r = state.get("r", 0.0) + g * g
        return theta - gamma * g / (jnp.sqrt(r) + eps), state
    if method == "rmsprop":                                  # Eqs. (4.47) and (4.48)
        state["r"] = r = rho * state.get("r", 0.0) + (1.0 - rho) * g * g
        return theta - gamma * g / (jnp.sqrt(r) + eps), state
    if method == "adam":                                     # Eqs. (4.51), (4.52), (4.54), (4.55)
        state["m"] = m = beta1 * state.get("m", 0.0) + (1.0 - beta1) * g
        state["r"] = r = beta2 * state.get("r", 0.0) + (1.0 - beta2) * (g * g)
        m_hat, r_hat = m / (1.0 - beta1**t), r / (1.0 - beta2**t)
        return theta - gamma * m_hat / (jnp.sqrt(r_hat) + eps), state
    raise ValueError(f"unknown method {method}")


def make_batches(n, batch_size, rng):
    """Shuffle the indices and split them into minibatches. From the week 38 exercises."""
    idx = rng.permutation(n)
    return [idx[i:i + batch_size] for i in range(0, n, batch_size)]
