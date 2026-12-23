from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import torch
import sionna

from sionna.phy import config

from neuralbeam.data.mobility_cdl import make_arrays
from neuralbeam.data.beam_feature_extraction import (
    make_codebooks,
    make_frequency_grid,
    calculate_frequency_response,
    calculate_beam_power,
)

from sionna.phy.channel.tr38901 import CDL


PROJECT_ROOT = Path.cwd()

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "mobility"
    / "multi_seed_speed_005_14"
)

CARRIER_FREQUENCY_HZ = 3.5e9
DELAY_SPREAD_S = 100e-9
CHANNEL_SAMPLING_HZ = 10e3

NUM_CHANNEL_TIME_STEPS = 200
NUM_TX_ANTENNAS = 64
NUM_ACTIVE_SUBCARRIERS = 200
NUM_BEAMS = 64

SPEEDS_MPS = [5.0, 10.0, 20.0, 30.0]

SEEDS = [
    13101,
    13102,
    13103,
    13104,
    13105,
]

HORIZONS = {
    "1ms": 10,
    "2ms": 20,
    "5ms": 50,
}

CONFIDENCE_T_VALUE_DF4 = 2.776445


def entropy_bits(values: np.ndarray) -> float:
    counts = np.bincount(
        values.reshape(-1),
        minlength=NUM_BEAMS,
    )

    probabilities = counts[counts > 0] / counts.sum()

    return float(
        -np.sum(
            probabilities * np.log2(probabilities)
        )
    )


def confidence_interval(
    values: list[float],
) -> dict:

    array = np.asarray(
        values,
        dtype=np.float64,
    )

    mean = float(np.mean(array))
    std = float(np.std(array, ddof=1))

    standard_error = std / np.sqrt(array.size)

    margin = (
        CONFIDENCE_T_VALUE_DF4
        * standard_error
    )

    return {
        "mean": mean,
        "std": std,
        "standard_error": float(standard_error),
        "ci95_lower": float(mean - margin),
        "ci95_upper": float(mean + margin),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
    }


def generate_realization(
    speed: float,
    seed: int,
    bs_array,
    ut_array,
    codebook: np.ndarray,
    frequencies: np.ndarray,
) -> dict:

    velocity = (
        float(speed),
        0.0,
        0.0,
    )

    config.seed = int(seed)

    velocity_tensor = torch.tensor(
        velocity,
        dtype=torch.float32,
    )

    cdl = CDL(
        model="A",
        delay_spread=DELAY_SPREAD_S,
        carrier_frequency=CARRIER_FREQUENCY_HZ,
        ut_array=ut_array,
        bs_array=bs_array,
        direction="downlink",
        ut_velocity=velocity_tensor,
        device="cpu",
    )

    h, tau = cdl(
        batch_size=1,
        num_time_steps=NUM_CHANNEL_TIME_STEPS,
        sampling_frequency=CHANNEL_SAMPLING_HZ,
    )

    h_np = h.detach().cpu().numpy()
    tau_np = tau.detach().cpu().numpy()

    expected_h_shape = (
        1,
        1,
        1,
        1,
        NUM_TX_ANTENNAS,
        23,
        NUM_CHANNEL_TIME_STEPS,
    )

    expected_tau_shape = (
        1,
        1,
        1,
        23,
    )

    if h_np.shape != expected_h_shape:
        raise RuntimeError(
            f"Unexpected channel shape: {h_np.shape}"
        )

    if tau_np.shape != expected_tau_shape:
        raise RuntimeError(
            f"Unexpected delay shape: {tau_np.shape}"
        )

    if not np.isfinite(h_np.real).all():
        raise ValueError("Non-finite channel real values.")

    if not np.isfinite(h_np.imag).all():
        raise ValueError("Non-finite channel imaginary values.")

    if not np.isfinite(tau_np).all():
        raise ValueError("Non-finite path delays.")

    response = calculate_frequency_response(
        h_np,
        tau_np,
        frequencies,
    )

    beam_power = calculate_beam_power(
        response,
        codebook,
    )

    if not np.isfinite(beam_power).all():
        raise ValueError("Non-finite beam power.")

    optimal_beam = np.argmax(
        beam_power,
        axis=-1,
    ).astype(np.int16)

    optimal_power = np.max(
        beam_power,
        axis=-1,
    )

    counts = np.bincount(
        optimal_beam.reshape(-1),
        minlength=NUM_BEAMS,
    )

    transition_rates = {}

    for horizon_name, offset in HORIZONS.items():
        current = optimal_beam[:-offset]
        future = optimal_beam[offset:]

        transition_rates[horizon_name] = float(
            np.mean(current != future)
        )

    return {
        "speed_mps": float(speed),
        "velocity_xyz_mps": list(velocity),
        "seed": int(seed),
        "mean_oracle_beam_power": float(
            np.mean(optimal_power)
        ),
        "mean_candidate_beam_power": float(
            np.mean(beam_power)
        ),
        "unique_optimal_beams": int(
            np.count_nonzero(counts)
        ),
        "dominant_beam": int(
            np.argmax(counts)
        ),
        "dominant_beam_fraction": float(
            counts.max() / counts.sum()
        ),
        "beam_entropy_bits": entropy_bits(
            optimal_beam
        ),
        "beam_counts": counts.tolist(),
        "transition_rates": transition_rates,
    }


def summarize_speed(
    results: list[dict],
) -> dict:

    metrics = [
        "mean_oracle_beam_power",
        "mean_candidate_beam_power",
        "unique_optimal_beams",
        "dominant_beam_fraction",
        "beam_entropy_bits",
    ]

    summary = {
        "num_realizations": len(results),
        "metrics": {},
        "transition_rates": {},
    }

    for metric in metrics:
        values = [
            float(item[metric])
            for item in results
        ]

        summary["metrics"][metric] = (
            confidence_interval(values)
        )

    for horizon in HORIZONS:
        values = [
            float(
                item["transition_rates"][horizon]
            )
            for item in results
        ]

        summary["transition_rates"][horizon] = (
            confidence_interval(values)
        )

    return summary


def main() -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    bs_array, ut_array = make_arrays()

    direct_codebook, _ = make_codebooks()
    frequencies = make_frequency_grid()

    report = {
        "experiment": "005.14",
        "title": "Multi-Seed Velocity Sensitivity Analysis",
        "status": "RUNNING",
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "sionna": sionna.__version__,
            "device": "CPU",
        },
        "configuration": {
            "channel_model": "CDL-A",
            "carrier_frequency_hz": CARRIER_FREQUENCY_HZ,
            "delay_spread_s": DELAY_SPREAD_S,
            "channel_sampling_hz": CHANNEL_SAMPLING_HZ,
            "channel_time_steps": NUM_CHANNEL_TIME_STEPS,
            "num_tx_antennas": NUM_TX_ANTENNAS,
            "num_active_subcarriers": NUM_ACTIVE_SUBCARRIERS,
            "num_beams": NUM_BEAMS,
            "subcarrier_spacing_hz": 15000,
            "direction": "+X",
            "speeds_mps": SPEEDS_MPS,
            "seeds": SEEDS,
            "beam_power_convention": "direct codebook, provisional",
            "physical_phase_convention": "unresolved",
        },
        "realizations": [],
        "speed_summary": {},
    }

    print("=" * 72)
    print("NEURALBEAM 6G — EXPERIMENT 005.14")
    print("MULTI-SEED VELOCITY SENSITIVITY ANALYSIS")
    print("=" * 72)

    print("Speeds:", SPEEDS_MPS)
    print("Seeds:", SEEDS)
    print("Expected realizations:", len(SPEEDS_MPS) * len(SEEDS))

    total = len(SPEEDS_MPS) * len(SEEDS)
    completed = 0

    for speed in SPEEDS_MPS:

        speed_results = []

        print("\n" + "-" * 72)
        print(f"SPEED: {speed:.1f} m/s")
        print("-" * 72)

        for seed in SEEDS:

            result = generate_realization(
                speed,
                seed,
                bs_array,
                ut_array,
                direct_codebook,
                frequencies,
            )

            speed_results.append(result)
            report["realizations"].append(result)

            completed += 1

            print(
                f"[{completed:02d}/{total:02d}] "
                f"seed={seed} "
                f"oracle_power={result['mean_oracle_beam_power']:.4f} "
                f"unique_beams={result['unique_optimal_beams']} "
                f"entropy={result['beam_entropy_bits']:.4f} "
                f"transitions={result['transition_rates']}"
            )

        summary = summarize_speed(speed_results)

        report["speed_summary"][str(speed)] = summary

        print("\nSpeed summary:")
        print(
            json.dumps(
                summary,
                indent=2,
            )
        )

    report["validation"] = {
        "expected_realizations": total,
        "completed_realizations": len(
            report["realizations"]
        ),
        "all_realizations_present": (
            len(report["realizations"]) == total
        ),
        "all_metrics_finite": all(
            np.isfinite(
                item["mean_oracle_beam_power"]
            )
            and np.isfinite(
                item["beam_entropy_bits"]
            )
            for item in report["realizations"]
        ),
        "all_transition_rates_valid": all(
            0.0 <= item["transition_rates"][horizon] <= 1.0
            for item in report["realizations"]
            for horizon in HORIZONS
        ),
    }

    report["status"] = "COMPLETED"

    output_path = (
        OUTPUT_DIR
        / "multi_seed_speed_report.json"
    )

    output_path.write_text(
        json.dumps(
            report,
            indent=2,
        )
    )

    print("\n" + "=" * 72)
    print("FINAL VALIDATION")
    print("=" * 72)

    print(
        json.dumps(
            report["validation"],
            indent=2,
        )
    )

    print("\nReport:", output_path)
    print("005.14 completed.")


if __name__ == "__main__":
    main()