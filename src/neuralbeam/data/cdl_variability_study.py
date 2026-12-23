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
OUTPUT_DIR = PROJECT_ROOT / "data" / "mobility" / "variability_005_13"

CARRIER_FREQUENCY_HZ = 3.5e9
DELAY_SPREAD_S = 100e-9
CHANNEL_SAMPLING_HZ = 10e3
NUM_CHANNEL_TIME_STEPS = 200
NUM_TX_ANTENNAS = 64
NUM_ACTIVE_SUBCARRIERS = 200
NUM_BEAMS = 64

HORIZONS = {
    "1ms": 10,
    "2ms": 20,
    "5ms": 50,
}

REPEAT_SEED = 13001
SEED_SWEEP = [13101, 13102, 13103, 13104, 13105]
SPEED_SEED = 13201
DIRECTION_SEED = 13301

ATOL = 1e-10
RTOL = 1e-8


def entropy_bits(values: np.ndarray) -> float:
    counts = np.bincount(
        values.reshape(-1),
        minlength=NUM_BEAMS,
    )

    probabilities = counts[counts > 0] / counts.sum()

    return float(
        -np.sum(probabilities * np.log2(probabilities))
    )


def validate_channel(
    h: np.ndarray,
    tau: np.ndarray,
) -> None:

    expected_h = (
        1,
        1,
        1,
        1,
        NUM_TX_ANTENNAS,
        23,
        NUM_CHANNEL_TIME_STEPS,
    )

    expected_tau = (1, 1, 1, 23)

    if h.shape != expected_h:
        raise ValueError(
            f"Unexpected channel shape: {h.shape}"
        )

    if tau.shape != expected_tau:
        raise ValueError(
            f"Unexpected delay shape: {tau.shape}"
        )

    if not np.isfinite(h.real).all():
        raise ValueError("Non-finite real channel coefficients.")

    if not np.isfinite(h.imag).all():
        raise ValueError("Non-finite imaginary channel coefficients.")

    if not np.isfinite(tau).all():
        raise ValueError("Non-finite path delays.")


def generate_realization(
    velocity: tuple[float, float, float],
    seed: int,
    bs_array,
    ut_array,
    codebook: np.ndarray,
    frequencies: np.ndarray,
) -> dict:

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

    validate_channel(h_np, tau_np)

    response = calculate_frequency_response(
        h_np,
        tau_np,
        frequencies,
    )

    beam_power = calculate_beam_power(
        response,
        codebook,
    )

    optimal_beam = np.argmax(
        beam_power,
        axis=-1,
    ).astype(np.int16)

    optimal_power = np.max(
        beam_power,
        axis=-1,
    )

    if not np.isfinite(beam_power).all():
        raise ValueError("Non-finite beam-power values.")

    transition_rates = {}

    for horizon_name, offset in HORIZONS.items():
        current = optimal_beam[:-offset]
        future = optimal_beam[offset:]

        transition_rates[horizon_name] = float(
            np.mean(current != future)
        )

    counts = np.bincount(
        optimal_beam.reshape(-1),
        minlength=NUM_BEAMS,
    )

    return {
        "seed": int(seed),
        "velocity_xyz_mps": list(velocity),
        "speed_mps": float(np.linalg.norm(velocity)),
        "mean_oracle_beam_power": float(
            np.mean(optimal_power)
        ),
        "mean_candidate_beam_power": float(
            np.mean(beam_power)
        ),
        "unique_optimal_beams": int(
            np.count_nonzero(counts)
        ),
        "dominant_beam": int(np.argmax(counts)),
        "dominant_beam_fraction": float(
            counts.max() / counts.sum()
        ),
        "beam_entropy_bits": entropy_bits(optimal_beam),
        "beam_counts": counts.tolist(),
        "transition_rates": transition_rates,
        "optimal_beam_indices": optimal_beam,
        "beam_power": beam_power,
        "channel_coefficients": h_np,
        "path_delays": tau_np,
        "frequency_response": response,
    }


def compare_repeatability(
    first: dict,
    second: dict,
) -> dict:

    comparisons = {}

    for name, key in (
        ("channel", "channel_coefficients"),
        ("path_delays", "path_delays"),
        ("frequency_response", "frequency_response"),
        ("beam_power", "beam_power"),
        ("beam_labels", "optimal_beam_indices"),
    ):
        a = first[key]
        b = second[key]

        comparisons[name] = {
            "max_absolute_difference": float(
                np.max(np.abs(a - b))
            ),
            "identical": bool(
                np.allclose(
                    a,
                    b,
                    rtol=RTOL,
                    atol=ATOL,
                )
            ),
        }

    comparisons["repeatability_pass"] = all(
        item["identical"]
        for item in comparisons.values()
        if isinstance(item, dict)
    )

    return comparisons


def compact_result(result: dict) -> dict:
    return {
        key: value
        for key, value in result.items()
        if key not in {
            "optimal_beam_indices",
            "beam_power",
            "channel_coefficients",
            "path_delays",
            "frequency_response",
        }
    }


def group_statistics(results: list[dict]) -> dict:

    fields = (
        "mean_oracle_beam_power",
        "beam_entropy_bits",
        "unique_optimal_beams",
        "dominant_beam_fraction",
    )

    summary = {}

    for field in fields:
        values = np.asarray(
            [item[field] for item in results],
            dtype=np.float64,
        )

        summary[field] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }

    for horizon in HORIZONS:
        values = np.asarray(
            [
                item["transition_rates"][horizon]
                for item in results
            ],
            dtype=np.float64,
        )

        summary[f"transition_{horizon}"] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }

    return summary


def print_group(
    title: str,
    results: list[dict],
) -> None:

    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)

    for result in results:
        print(
            f"seed={result['seed']} "
            f"velocity={result['velocity_xyz_mps']} "
            f"speed={result['speed_mps']:.2f} "
            f"oracle_power={result['mean_oracle_beam_power']:.5f} "
            f"unique_beams={result['unique_optimal_beams']} "
            f"entropy={result['beam_entropy_bits']:.5f} "
            f"transitions={result['transition_rates']}"
        )

    print("\nGroup statistics:")
    print(
        json.dumps(
            group_statistics(results),
            indent=2,
        )
    )


def main() -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    bs_array, ut_array = make_arrays()

    direct_codebook, _ = make_codebooks()
    frequencies = make_frequency_grid()

    report = {
        "experiment": "005.13",
        "title": "Controlled CDL Variability Study",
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
            "subcarrier_spacing_hz": 15000,
            "beam_power_convention": "direct codebook, provisional",
            "physical_phase_convention": "unresolved",
        },
        "repeatability": {},
        "seed_sensitivity": {},
        "speed_sensitivity": {},
        "direction_sensitivity": {},
    }

    print("=" * 72)
    print("NEURALBEAM 6G — EXPERIMENT 005.13")
    print("CONTROLLED CDL VARIABILITY STUDY")
    print("=" * 72)

    fixed_velocity = (10.0, 0.0, 0.0)

    first = generate_realization(
        fixed_velocity,
        REPEAT_SEED,
        bs_array,
        ut_array,
        direct_codebook,
        frequencies,
    )

    second = generate_realization(
        fixed_velocity,
        REPEAT_SEED,
        bs_array,
        ut_array,
        direct_codebook,
        frequencies,
    )

    repeatability = compare_repeatability(
        first,
        second,
    )

    report["repeatability"] = repeatability

    print("\nREPEATABILITY")
    print(json.dumps(repeatability, indent=2))

    seed_results = []

    for seed in SEED_SWEEP:
        seed_results.append(
            generate_realization(
                fixed_velocity,
                seed,
                bs_array,
                ut_array,
                direct_codebook,
                frequencies,
            )
        )

    report["seed_sensitivity"] = {
        "results": [
            compact_result(item)
            for item in seed_results
        ],
        "statistics": group_statistics(seed_results),
    }

    print_group(
        "SEED SENSITIVITY — FIXED VELOCITY",
        seed_results,
    )

    speed_velocities = [
        (5.0, 0.0, 0.0),
        (10.0, 0.0, 0.0),
        (20.0, 0.0, 0.0),
        (30.0, 0.0, 0.0),
    ]

    speed_results = []

    for velocity in speed_velocities:
        speed_results.append(
            generate_realization(
                velocity,
                SPEED_SEED,
                bs_array,
                ut_array,
                direct_codebook,
                frequencies,
            )
        )

    report["speed_sensitivity"] = {
        "results": [
            compact_result(item)
            for item in speed_results
        ],
        "statistics": group_statistics(speed_results),
    }

    print_group(
        "SPEED SENSITIVITY — FIXED DIRECTION AND SEED",
        speed_results,
    )

    direction_velocities = [
        (10.0, 0.0, 0.0),
        (0.0, 10.0, 0.0),
        (-10.0, 0.0, 0.0),
        (0.0, -10.0, 0.0),
    ]

    direction_results = []

    for velocity in direction_velocities:
        direction_results.append(
            generate_realization(
                velocity,
                DIRECTION_SEED,
                bs_array,
                ut_array,
                direct_codebook,
                frequencies,
            )
        )

    report["direction_sensitivity"] = {
        "results": [
            compact_result(item)
            for item in direction_results
        ],
        "statistics": group_statistics(direction_results),
    }

    print_group(
        "DIRECTION SENSITIVITY — FIXED SPEED AND SEED",
        direction_results,
    )

    report["status"] = "COMPLETED"

    report["validation"] = {
        "repeatability_pass": repeatability[
            "repeatability_pass"
        ],
        "seed_sweep_count": len(seed_results),
        "speed_sweep_count": len(speed_results),
        "direction_sweep_count": len(direction_results),
        "finite_results": all(
            np.isfinite(
                item["mean_oracle_beam_power"]
            )
            and np.isfinite(
                item["beam_entropy_bits"]
            )
            for group in (
                seed_results,
                speed_results,
                direction_results,
            )
            for item in group
        ),
    }

    output_path = (
        OUTPUT_DIR / "cdl_variability_report.json"
    )

    output_path.write_text(
        json.dumps(report, indent=2)
    )

    print("\n" + "=" * 72)
    print("FINAL VALIDATION")
    print("=" * 72)
    print(json.dumps(report["validation"], indent=2))
    print("\nReport:", output_path)
    print("005.13 completed.")


if __name__ == "__main__":
    main()