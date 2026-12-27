"""A complete `config.json`, for tests that care about only a few of its fields."""

from __future__ import annotations

from typing import Any


def run_config_dict(
    *,
    dataset: str | dict[str, Any] = "gaussian",
    dim: int = 2,
    variables: list[str] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """What `deconvolve train` records, as decoded JSON, with `overrides` applied.

    Supply the full dataset object or select a fixture by name and dimension.
    """
    if dataset == "jets":
        names = (
            ["m", "M", "w", "tau21", "zg", "sdm"][:dim]
            if variables is None
            else variables
        )
        dataset = {"name": "jets", "variables": names}
    elif dataset == "arrays":
        names = [f"dim_{i}" for i in range(dim)] if variables is None else variables
        dataset = {"name": "arrays", "variables": names}
    elif dataset == "gaussian":
        identity = [[float(i == j) for j in range(dim)] for i in range(dim)]
        dataset = {
            "name": "gaussian",
            "dim": dim,
            "mu_gen": [0.0] * dim,
            "mu_true": [0.5] * dim,
            "cov_gen": identity,
            "cov_true": identity,
            "cov_detector": identity,
        }
    return {
        "batch_size": 64,
        "n_samples": 400,
        "mc_ratio": 1.0,
        "dataset": dataset,
        "seed": 0,
        "data_seed": 42,
        "hidden_units": 4,
        "n_layers": 1,
        "n_epochs": 3,
        "n_disc_steps": 2,
        "lr_g": 3e-5,
        "lr_d": 1e-4,
        "lambda_dispersion": 0.015,
        "objective": "bce",
        "lambda_gp": 10.0,
        "mmd_subsample": 16384,
        "mmd_sigmas_detector": [0.5, 2**-0.5, 1.0, 2**0.5, 2.0],
        "mmd_sigmas_particle": [],
        "mmd_test": 1e-4,
        "best_epoch": 2,
        **overrides,
    }
