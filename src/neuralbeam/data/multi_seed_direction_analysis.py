from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import torch
import sionna

from sionna.phy import config
from sionna.phy.channel.tr38901 import CDL

from neuralbeam.data.mobility_cdl import make_arrays

from neuralbeam.data.beam_feature_extraction import (
    make_codebooks,
    make_frequency_grid,
    calculate_frequency_response,
    calculate_beam_power,
)


PROJECT_ROOT = Path.cwd()

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "mobility"
    / "multi_seed_direction_005_16"
)

CARRIER_FREQUENCY_HZ = 3.5e9
DELAY_SPREAD_S = 100e-9
CHANNEL_SAMPLING_HZ = 10e3

NUM_CHANNEL_TIME_STEPS = 200
NUM_TX_ANTENNAS = 64
NUM_ACTIVE_SUBCARRIERS = 200
NUM_BEAMS = 64

SPEED_MPS = 10.0

DIRECTIONS = {
    "+X": (1.0, 0.0, 0.0),
    "+Y": (0.0, 1.0, 0.0),
    "-X": (-1.0, 0.0, 0.0),
    "-Y": (0.0, -1.0, 0.0),
}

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

T_CRITICAL_DF4 = 2.776445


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


def confidence_interval(values: list[float]) -> dict:

    array = np.asarray(
        values,
        dtype=np.float64,
    )

    mean = float(np.mean(array))
    std = float(np.std(array, ddof=1))

    standard_error = std / np.sqrt(len(array))

    margin = T_CRITICAL_DF4 * standard_error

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
    direction_name: str,
    direction_vector: tuple,
    seed: int,
    bs_array,
    ut_array,
    codebook: np.ndarray,
    frequencies: np.ndarray,
) -> dict:

    velocity = tuple(
        SPEED_MPS * component
        for component in direction_vector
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
        1, 1, 1, 1,
        NUM_TX_ANTENNAS,
        23,
        NUM_CHANNEL_TIME_STEPS,
    )

    expected_tau_shape = (1, 1, 1, 23)

    if h_np.shape != expected_h_shape:
        raise ValueError(
            f"Unexpected channel shape: {h_np.shape}"
        )

    if tau_np.shape != expected_tau_shape:
        raise ValueError(
            f"Unexpected delay shape: {tau_np.shape}"
        )

    if not np.isfinite(h_np.real).all():
        raise ValueError("Invalid channel real values.")

    if not np.isfinite(h_np.imag).all():
        raise ValueError("Invalid channel imaginary values.")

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
        raise ValueError("Invalid beam-power values.")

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
        "direction": direction_name,
        "direction_vector": list(direction_vector),
        "velocity_xyz_mps": list(velocity),
        "speed_mps": float(
            np.linalg.norm(velocity)
        ),
        "seed": int(seed),
        "mean_oracle_beam_power": float(
            np.mean(optimal_power)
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


def summarize_direction(results: list[dict]) -> dict:

    summary = {
        "num_realizations": len(results),
        "metrics": {},
        "transition_rates": {},
    }

    metrics = [
        "mean_oracle_beam_power",
        "unique_optimal_beams",
        "dominant_beam_fraction",
        "beam_entropy_bits",
    ]

    for metric in metrics:

        values = [
            item[metric]
            for item in results
        ]

        summary["metrics"][metric] = (
            confidence_interval(values)
        )

    for horizon in HORIZONS:

        values = [
            item["transition_rates"][horizon]
            for item in results
        ]

        summary["transition_rates"][horizon] = (
            confidence_interval(values)
        )

    return summary


def paired_comparison(
    first: np.ndarray,
    second: np.ndarray,
) -> dict:

    differences = second - first

    mean = float(np.mean(differences))

    std = float(
        np.std(differences, ddof=1)
    )

    standard_error = std / np.sqrt(len(differences))

    margin = T_CRITICAL_DF4 * standard_error

    return {
        "individual_differences": differences.tolist(),
        "mean_difference": mean,
        "std_difference": std,
        "standard_error": float(standard_error),
        "ci95_lower": float(mean - margin),
        "ci95_upper": float(mean + margin),
        "seeds_with_increase": int(
            np.count_nonzero(differences > 0)
        ),
        "seeds_with_decrease": int(
            np.count_nonzero(differences < 0)
        ),
        "seeds_unchanged": int(
            np.count_nonzero(differences == 0)
        ),
    }


def main() -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    bs_array, ut_array = make_arrays()

    direct_codebook, _ = make_codebooks()
    frequencies = make_frequency_grid()

    report = {
        "experiment": "005.16",
        "title": "Multi-Seed Direction Sensitivity Analysis",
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
            "num_time_steps": NUM_CHANNEL_TIME_STEPS,
            "num_tx_antennas": NUM_TX_ANTENNAS,
            "num_active_subcarriers": NUM_ACTIVE_SUBCARRIERS,
            "num_beams": NUM_BEAMS,
            "speed_mps": SPEED_MPS,
            "directions": DIRECTIONS,
            "seeds": SEEDS,
            "beam_power_convention": "direct codebook, provisional",
            "physical_phase_convention": "unresolved",
        },
        "realizations": [],
        "direction_summary": {},
        "paired_comparisons": {},
    }

    total = len(DIRECTIONS) * len(SEEDS)
    completed = 0

    print("=" * 72)
    print("NEURALBEAM 6G — EXPERIMENT 005.16")
    print("MULTI-SEED DIRECTION SENSITIVITY ANALYSIS")
    print("=" * 72)

    print("Directions:", list(DIRECTIONS))
    print("Seeds:", SEEDS)
    print("Expected realizations:", total)

    direction_results = {}

    for direction_name, direction_vector in DIRECTIONS.items():

        results = []

        print("\n" + "-" * 72)
        print(f"DIRECTION: {direction_name}")
        print("-" * 72)

        for seed in SEEDS:

            result = generate_realization(
                direction_name,
                direction_vector,
                seed,
                bs_array,
                ut_array,
                direct_codebook,
                frequencies,
            )

            results.append(result)
            report["realizations"].append(result)

            completed += 1

            print(
                f"[{completed:02d}/{total:02d}] "
                f"seed={seed} "
                f"power={result['mean_oracle_beam_power']:.4f} "
                f"unique={result['unique_optimal_beams']} "
                f"entropy={result['beam_entropy_bits']:.4f} "
                f"transitions={result['transition_rates']}"
            )

        direction_results[direction_name] = results

        summary = summarize_direction(results)

        report["direction_summary"][direction_name] = summary

        print("\nDirection summary:")
        print(
            json.dumps(
                summary,
                indent=2,
            )
        )

    reference_direction = "+X"

    for direction_name in DIRECTIONS:

        if direction_name == reference_direction:
            continue

        report["paired_comparisons"][direction_name] = {}

        for horizon in HORIZONS:

            reference_values = np.array([
                item["transition_rates"][horizon]
                for item in direction_results[reference_direction]
            ])

            comparison_values = np.array([
                item["transition_rates"][horizon]
                for item in direction_results[direction_name]
            ])

            comparison = paired_comparison(
                reference_values,
                comparison_values,
            )

            report["paired_comparisons"][
                direction_name
            ][horizon] = comparison

            print(
                f"\n{reference_direction} -> "
                f"{direction_name}, {horizon}: "
                f"difference={comparison['mean_difference']:.5f}, "
                f"CI=[{comparison['ci95_lower']:.5f}, "
                f"{comparison['ci95_upper']:.5f}]"
            )

    report["status"] = "COMPLETED"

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

    output_path = (
        OUTPUT_DIR
        / "multi_seed_direction_report.json"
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
    print("005.16 completed.")


if __name__ == "__main__":
    main()