"""Reproduce the five sensitivity sweeps in panels (b)-(f)."""

from pathlib import Path

import numpy as np


T = 128
LAMBDA = 8
N_TRIAL = 1000
SEED = 20260613
RELATIVE_ERROR_THRESHOLD = 1 / 128

MODULATOR_SIGMAS = np.linspace(0.0, 0.2, 201)
SIGNED_SWEEPS = {
    "mux_theta": np.linspace(-0.2, 0.2, 81),
    "phase": np.linspace(-0.2, 0.2, 81),
    "wdm_mux": np.linspace(-0.3, 0.3, 81),
    "wdm_coupler": np.linspace(-0.3, 0.3, 81),
}
CSV_NAME = "sensitivity_final_results.csv"


def normalized_inputs(rng, n_trial=N_TRIAL):
    """Generate X,Y ~ Uniform(0,1), then normalize mean square to 1 per trial."""
    x = rng.uniform(0.0, 1.0, size=(n_trial, T, LAMBDA))
    y = rng.uniform(0.0, 1.0, size=(n_trial, T, LAMBDA))

    x /= np.sqrt(np.mean(x**2, axis=(1, 2), keepdims=True))
    y /= np.sqrt(np.mean(y**2, axis=(1, 2), keepdims=True))
    return x, y


def rms_relative_error(error, ideal):
    return np.sqrt(np.sum(error**2) / np.sum(ideal**2))


def run_modulator_with_inputs(rng, sigma, x, y):
    ideal = np.sum(x * y, axis=(1, 2))
    eps_x = rng.normal(0.0, sigma, size=x.shape)
    eps_y = rng.normal(0.0, sigma, size=y.shape)
    error = np.sum(x * y * (eps_x + eps_y), axis=(1, 2))
    return rms_relative_error(error, ideal)


def run_modulator_sweep(rng, sigmas):
    x, y = normalized_inputs(rng)
    unit_rmsre = run_modulator_with_inputs(rng, 1.0, x, y)
    return sigmas * unit_rmsre


def signed_mux_theta(delta):
    # Static model A: 4 MZIs on X plus 4 MZIs on Y, all with the same residual.
    return -delta**2


def signed_phase(delta):
    return -0.5 * delta**2


def signed_wdm_mux(delta):
    # For the simplest signed sweep, every wavelength and MZI has the same residual.
    return -delta**2


def signed_wdm_coupler(rng, delta):
    x, y = normalized_inputs(rng)
    xy = x * y
    ideal = np.sum(xy, axis=(1, 2))
    p_lambda = np.sum(xy, axis=1)
    q_lambda = np.sum(x**2 - y**2, axis=1)

    gain_error = -0.5 * np.sum(p_lambda * delta**2, axis=1)
    leakage_error = 0.5 * np.sum(q_lambda * delta, axis=1)
    relative_error = (gain_error + leakage_error) / ideal
    return np.mean(relative_error)


def run(output_dir: Path) -> Path:
    modulator_rmsre = run_modulator_sweep(np.random.default_rng(SEED), MODULATOR_SIGMAS)
    # The signed coupler sweep has its own stream, as in the accepted run.
    signed_rng = np.random.default_rng(SEED + 1)
    signed_results = {
        "mux_theta": signed_mux_theta(SIGNED_SWEEPS["mux_theta"]),
        "phase": signed_phase(SIGNED_SWEEPS["phase"]),
        "wdm_mux": signed_wdm_mux(SIGNED_SWEEPS["wdm_mux"]),
        "wdm_coupler": np.array([
            signed_wdm_coupler(signed_rng, delta) for delta in SIGNED_SWEEPS["wdm_coupler"]
        ]),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / CSV_NAME
    signed_sigmas = np.concatenate((-MODULATOR_SIGMAS[:0:-1], MODULATOR_SIGMAS))
    signed_rmsre = np.concatenate((modulator_rmsre[:0:-1], modulator_rmsre))
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("experiment,x_value,relative_error\n")
        for x_value, relative_error in zip(signed_sigmas, signed_rmsre):
            f.write(f"modulator,{x_value:.12g},{relative_error:.12g}\n")
        for name, values in signed_results.items():
            for x_value, mean_re in zip(SIGNED_SWEEPS[name], values):
                f.write(f"{name},{x_value:.12g},{abs(mean_re):.12g}\n")
    return path
