"""
Trains the final configurations and two controls over ten seeds and saves them to results/.

LLM-assisted
------------
Tool: Claude Opus 5.5 (Anthropic, November–December 2026)
Level: 3 - Skeleton
Role: We chose the final configurations from our scans and the two controls (ReLU and the naive network).
Claude wrote the script that trains them over ten seeds.
"""

import json

from src.training import train_config, RESULTS_DIR

n_seeds = 10

kink_free = {"sizes": [2, 50, 50, 50, 50, 50, 1], "learning_rate": 1e-2, "activation": "gelu",
             "n_col": 4000, "placement": "kink"}
pinn = {"sizes": [2, 50, 50, 50, 1], "learning_rate": 3e-3, "activation": "gelu",
        "n_col": 4000, "placement": "uniform", "w_initial": 10.0, "w_boundary": 10.0}

# name: (method, settings)
configs = {
    "kink_free": ("kink_free", kink_free),
    "kink_free_uniform": ("kink_free", {**kink_free, "placement": "uniform"}),
    "pinn": ("pinn", pinn),
    "naive": ("naive", kink_free),
    "relu": ("kink_free", {**kink_free, "activation": "relu"}),
}

with open(RESULTS_DIR / "final_configs.json", "w") as f:       # final_test.py reads the settings from here
    json.dump({name: {"method": method, **settings} for name, (method, settings) in configs.items()}, f, indent=1)

for name, (method, settings) in configs.items():
    for i in range(n_seeds):
        train_config(method, seed_offset=i, **settings, name=f"final_{name}_seed{i}")
