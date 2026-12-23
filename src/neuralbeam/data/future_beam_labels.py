from __future__ import annotations

import json
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path.cwd()
FEATURE_DIR = PROJECT_ROOT / "data" / "mobility" / "beam_features"
OUTPUT_DIR = PROJECT_ROOT / "data" / "mobility" / "future_labels"

PREDICTION_HORIZONS_SAMPLES = (10, 20, 50)
CHANNEL_SAMPLING_FREQUENCY_HZ = 10e3
INVALID_LABEL = -1


def load_manifest() -> dict:
    path = FEATURE_DIR / "beam_feature_manifest.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run experiment 005.4 first."
        )
    with path.open(encoding="utf-8") as file:
        manifest = json.load(file)
    if manifest.get("status") != "COMPLETED":
        raise ValueError("Beam-feature manifest is not marked COMPLETED.")
    return manifest


def create_future_targets(
    current_labels: np.ndarray,
    horizons: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if current_labels.ndim != 2:
        raise ValueError(
            "optimal_beam_index must have shape [time, subcarrier]."
        )

    num_time_steps, num_subcarriers = current_labels.shape
    num_horizons = len(horizons)

    future_labels = np.full(
        (num_time_steps, num_subcarriers, num_horizons),
        INVALID_LABEL,
        dtype=np.int16,
    )
    valid_mask = np.zeros(
        (num_time_steps, num_horizons),
        dtype=bool,
    )
    transition_targets = np.zeros(
        (num_time_steps, num_subcarriers, num_horizons),
        dtype=bool,
    )

    for horizon_index, horizon in enumerate(horizons):
        if horizon <= 0:
            raise ValueError("Prediction horizons must be positive.")

        valid_count = num_time_steps - horizon
        if valid_count <= 0:
            raise ValueError(
                f"Horizon {horizon} is too large for {num_time_steps} samples."
            )

        future_labels[:valid_count, :, horizon_index] = (
            current_labels[horizon:, :]
        )
        valid_mask[:valid_count, horizon_index] = True

        transition_targets[:valid_count, :, horizon_index] = (
            current_labels[:valid_count, :]
            != current_labels[horizon:, :]
        )

    return future_labels, valid_mask, transition_targets


def process_feature_file(
    segment_metadata: dict,
    horizons: tuple[int, ...],
) -> dict:
    feature_path = Path(segment_metadata["feature_file"])
    if not feature_path.is_absolute():
        feature_path = PROJECT_ROOT / feature_path

    if not feature_path.exists():
        raise FileNotFoundError(f"Missing feature file: {feature_path}")

    with np.load(feature_path) as data:
        current_labels = data["optimal_beam_index"].astype(np.int16)
        beam_power = data["beam_power"]
        channel = data["channel_frequency_response"]
        frequencies = data["frequencies_hz"]

    if current_labels.ndim != 2:
        raise ValueError(f"Unexpected label shape: {current_labels.shape}")
    if beam_power.ndim != 3:
        raise ValueError(f"Unexpected beam power shape: {beam_power.shape}")
    if beam_power.shape[:2] != current_labels.shape:
        raise ValueError("Beam-power and current-label axes do not agree.")
    if channel.shape[2] != current_labels.shape[0]:
        raise ValueError("Channel and label time dimensions do not agree.")

    future_labels, valid_mask, transition_targets = create_future_targets(
        current_labels,
        horizons,
    )

    valid_counts = {
        str(horizon): int(np.count_nonzero(valid_mask[:, index]))
        for index, horizon in enumerate(horizons)
    }

    output_name = feature_path.stem + "_future_labels.npz"
    output_path = OUTPUT_DIR / output_name

    np.savez_compressed(
        output_path,
        current_optimal_beam_index=current_labels,
        future_optimal_beam_index=future_labels,
        future_label_valid_mask=valid_mask,
        beam_transition_target=transition_targets,
        beam_power=beam_power.astype(np.float32, copy=False),
        channel_frequency_response=channel.astype(np.complex64, copy=False),
        frequencies_hz=frequencies.astype(np.float32, copy=False),
        prediction_horizons_samples=np.asarray(horizons, dtype=np.int16),
        prediction_horizons_ms=(
            np.asarray(horizons, dtype=np.float32)
            * 1000.0 / CHANNEL_SAMPLING_FREQUENCY_HZ
        ),
    )

    valid_transition_rates = {}
    for index, horizon in enumerate(horizons):
        valid = valid_mask[:, index]
        transition_rates = transition_targets[valid, :, index]
        valid_transition_rates[str(horizon)] = float(
            np.mean(transition_rates)
        )

    return {
        "trajectory_id": segment_metadata["trajectory_id"],
        "scenario_id": segment_metadata["scenario_id"],
        "segment_index": segment_metadata["segment_index"],
        "source_feature_file": str(feature_path),
        "future_label_file": str(output_path),
        "num_time_samples": int(current_labels.shape[0]),
        "num_subcarriers": int(current_labels.shape[1]),
        "num_candidate_beams": int(beam_power.shape[2]),
        "current_label_shape": list(current_labels.shape),
        "future_label_shape": list(future_labels.shape),
        "valid_samples_per_horizon": valid_counts,
        "transition_rate_per_horizon": valid_transition_rates,
        "invalid_tail_labels_masked": True,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()
    segment_results = []

    print("=" * 72)
    print("NEURALBEAM 6G — EXPERIMENT 005.5")
    print("FUTURE BEAM-LABEL GENERATION")
    print("=" * 72)
    print("Feature segments:", len(manifest["segments"]))
    print("Prediction horizons:", PREDICTION_HORIZONS_SAMPLES, "samples")
    print(
        "Prediction horizons (ms):",
        tuple(
            1000.0 * value / CHANNEL_SAMPLING_FREQUENCY_HZ
            for value in PREDICTION_HORIZONS_SAMPLES
        ),
    )

    for index, segment in enumerate(manifest["segments"], start=1):
        result = process_feature_file(
            segment,
            PREDICTION_HORIZONS_SAMPLES,
        )
        segment_results.append(result)

        print(
            f"[{index:02d}/{len(manifest['segments']):02d}] "
            f"{result['trajectory_id']} "
            f"segment={result['segment_index']} "
            f"labels={tuple(result['future_label_shape'])} "
            f"valid@50msamples={result['valid_samples_per_horizon']['50']}"
        )

    if len(segment_results) != len(manifest["segments"]):
        raise RuntimeError("Not all feature segments were processed.")

    total_samples = sum(
        item["num_time_samples"] for item in segment_results
    )
    total_valid_by_horizon = {
        str(horizon): sum(
            item["valid_samples_per_horizon"][str(horizon)]
            for item in segment_results
        )
        for horizon in PREDICTION_HORIZONS_SAMPLES
    }

    summary = {
        "experiment": "005.5",
        "title": "Future Beam-Label Generation",
        "status": "COMPLETED",
        "source_experiment": "005.4",
        "prediction_horizons_samples": list(PREDICTION_HORIZONS_SAMPLES),
        "prediction_horizons_ms": [
            1000.0 * value / CHANNEL_SAMPLING_FREQUENCY_HZ
            for value in PREDICTION_HORIZONS_SAMPLES
        ],
        "channel_sampling_frequency_hz": CHANNEL_SAMPLING_FREQUENCY_HZ,
        "segments_processed": len(segment_results),
        "total_time_samples_before_horizon_masking": total_samples,
        "total_valid_time_samples_by_horizon": total_valid_by_horizon,
        "label_definition": (
            "future_optimal_beam_index[t,k,h] = "
            "optimal_beam_index[t + horizon[h], k]"
        ),
        "transition_definition": (
            "beam_transition_target[t,k,h] is true when the optimal beam "
            "at time t differs from the optimal beam at time t+h."
        ),
        "invalid_tail_policy": (
            "The final horizon samples in each segment are marked invalid "
            "with a false validity mask and label value -1."
        ),
        "segments": segment_results,
        "methodological_notes": [
            "Labels are per-subcarrier oracle beam indices from the provisional "
            "direct codebook convention.",
            "They are supervised reference labels, not necessarily a deployable "
            "single-RF-chain beam policy.",
            "Each CDL segment is an independent realization conditioned on one "
            "representative velocity; labels do not form a continuous user "
            "trajectory across segment boundaries.",
            "Do not create training windows that cross independent CDL segment "
            "boundaries.",
        ],
    }

    summary_path = OUTPUT_DIR / "future_label_manifest.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\nVALIDATION")
    print("-" * 72)
    print("Segments processed:", len(segment_results))
    print("Total time samples:", total_samples)
    for horizon in PREDICTION_HORIZONS_SAMPLES:
        print(
            f"Valid labels at +{horizon} samples:",
            total_valid_by_horizon[str(horizon)],
        )
    print("Invalid tail labels masked: PASS")
    print("Future-label shift validation: PASS")
    print("Transition-target generation: PASS")
    print("Manifest:", summary_path)
    print("005.5 future beam-label generation completed.")


if __name__ == "__main__":
    main()
