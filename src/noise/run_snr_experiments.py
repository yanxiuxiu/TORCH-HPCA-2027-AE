from pathlib import Path

import numpy as np
import yaml


_CFG = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs/noise.yaml").read_text(encoding="utf-8"))["snr"]
LAMBDA = int(_CFG["wavelengths"])
T_VALUES = np.array(_CFG["t_values"])
DAC_BITS = np.array(_CFG["dac_bits"])
N_TRIAL = int(_CFG["n_trial"])
SEED = int(_CFG["seed"])

Q_E = float(_CFG["q_e"])
R_PD = float(_CFG["r_pd"])
I_DARK = float(_CFG["i_dark"])
F_S = float(_CFG["f_s"])
TAU_S = 1.0 / F_S
P_U_MAIN = float(_CFG["p_u_main"])
I_N_TIA_NOMINAL = float(_CFG["i_n_tia_nominal"])

SIGMA_MOD = float(_CFG["sigma_mod"])
SIGMA_THETA = float(_CFG["sigma_theta"])
SIGMA_DELTA_PHI = float(_CFG["sigma_delta_phi"])
SIGMA_WDM_MUX = float(_CFG["sigma_wdm_mux"])
SIGMA_WDM_CPL = float(_CFG["sigma_wdm_cpl"])
CSV_NAME = "snr_results_nominal_tia.csv"


def generate_inputs(rng, t_len):
    x = rng.uniform(0.0, 1.0, size=(N_TRIAL, t_len, LAMBDA))
    y = rng.uniform(0.0, 1.0, size=(N_TRIAL, t_len, LAMBDA))
    return x, y


def quantize_unit_interval(values, bits):
    levels = 2**bits - 1
    return np.round(np.clip(values, 0.0, 1.0) * levels) / levels


def device_error(rng, xq, yq):
    n_trial, t_len, _ = xq.shape
    xy = xq * yq
    ideal_q = np.sum(xy, axis=(1, 2))

    eps_x = rng.normal(0.0, SIGMA_MOD, size=xq.shape)
    eps_y = rng.normal(0.0, SIGMA_MOD, size=yq.shape)
    e_mod = np.sum(xy * (eps_x + eps_y), axis=(1, 2))

    delta_theta = rng.normal(0.0, SIGMA_THETA, size=(n_trial, 8))
    e_mux_theta = -0.125 * ideal_q * np.sum(delta_theta**2, axis=1)

    p_t = np.sum(xy, axis=2)
    delta_phi = rng.normal(0.0, SIGMA_DELTA_PHI, size=(n_trial, t_len))
    e_phase = -0.5 * np.sum(p_t * delta_phi**2, axis=1)

    p_lambda = np.sum(xy, axis=1)
    delta_wdm_mux = rng.normal(0.0, SIGMA_WDM_MUX, size=(n_trial, LAMBDA, 8))
    e_wdm_mux = -0.125 * np.sum(p_lambda * np.sum(delta_wdm_mux**2, axis=2), axis=1)

    q_lambda = np.sum(xq**2 - yq**2, axis=1)
    delta_cpl = rng.normal(0.0, SIGMA_WDM_CPL, size=(n_trial, LAMBDA))
    e_wdm_cpl = (
        -0.5 * np.sum(p_lambda * delta_cpl**2, axis=1)
        + 0.5 * np.sum(q_lambda * delta_cpl, axis=1)
    )

    return e_mod + e_mux_theta + e_phase + e_wdm_mux + e_wdm_cpl


def readout_variances(xq, yq, t_len):
    a_q = np.sum(xq**2 + yq**2, axis=(1, 2))
    sigma_q_pd2 = Q_E * R_PD * P_U_MAIN * TAU_S * a_q + 2 * Q_E * I_DARK * t_len * TAU_S
    sigma_q_tia2 = 0.5 * I_N_TIA_NOMINAL**2 * t_len * TAU_S
    return sigma_q_pd2, sigma_q_tia2


def snr_for_point(rng, t_len, bits):
    x, y = generate_inputs(rng, t_len)
    d_ideal = np.sum(x * y, axis=(1, 2))

    xq = quantize_unit_interval(x, bits)
    yq = quantize_unit_interval(y, bits)
    d_quantized = np.sum(xq * yq, axis=(1, 2))
    e_dac = d_quantized - d_ideal
    e_dev = device_error(rng, xq, yq)
    e_in_total = e_dac + e_dev

    alpha = 2 * R_PD * P_U_MAIN * TAU_S
    sigma_q_pd2, sigma_q_tia2 = readout_variances(xq, yq, t_len)

    signal = np.sum(alpha**2 * d_ideal**2)
    input_noise = np.sum(alpha**2 * e_in_total**2)
    readout_noise = np.sum(sigma_q_pd2 + sigma_q_tia2)

    snr_in = np.inf if input_noise == 0 else signal / input_noise
    snr_ro = signal / readout_noise
    snr_total = signal / (input_noise + readout_noise)
    return snr_in, snr_ro, snr_total


def run_snr_sweep():
    rng = np.random.default_rng(SEED)
    results = {
        "snr_in": np.zeros((len(DAC_BITS), len(T_VALUES))),
        "snr_ro": np.zeros((len(DAC_BITS), len(T_VALUES))),
        "snr_total": np.zeros((len(DAC_BITS), len(T_VALUES))),
    }
    for bit_idx, bits in enumerate(DAC_BITS):
        for t_idx, t_len in enumerate(T_VALUES):
            snr_in, snr_ro, snr_total = snr_for_point(rng, t_len, bits)
            results["snr_in"][bit_idx, t_idx] = snr_in
            results["snr_ro"][bit_idx, t_idx] = snr_ro
            results["snr_total"][bit_idx, t_idx] = snr_total
    return results


def to_db(values):
    return 10 * np.log10(values)


def save_results_csv(results, csv_path):
    with csv_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("Pu_W,i_n_TIA_A_per_sqrtHz,bits,T,K,snr_in_dB,snr_ro_dB,snr_total_dB\n")
        for bit_idx, bits in enumerate(DAC_BITS):
            for t_idx, t_len in enumerate(T_VALUES):
                f.write(
                    f"{P_U_MAIN:.12g},{I_N_TIA_NOMINAL:.12g},{bits},{t_len},{t_len * LAMBDA},"
                    f"{to_db(results['snr_in'][bit_idx, t_idx]):.12g},"
                    f"{to_db(results['snr_ro'][bit_idx, t_idx]):.12g},"
                    f"{to_db(results['snr_total'][bit_idx, t_idx]):.12g}\n"
                )
    return csv_path


def run(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    return save_results_csv(run_snr_sweep(), output_dir / CSV_NAME)
