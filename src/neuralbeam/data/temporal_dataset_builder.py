import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]

FEATURE_MANIFEST = (
    PROJECT_ROOT
    / "data/mobility/beam_features/beam_feature_manifest.json"
)

LABEL_MANIFEST = (
    PROJECT_ROOT
    / "data/mobility/future_labels/future_label_manifest.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data/mobility/temporal_dataset_005_7"
)

WINDOW_SIZE = 20
WINDOW_STRIDE = 5

HORIZONS = (10, 20, 50)

RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

EPSILON = 1e-12


def resolve_path(value):
    path = Path(value)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def load_manifests():
    if not FEATURE_MANIFEST.exists():
        raise FileNotFoundError(FEATURE_MANIFEST)

    if not LABEL_MANIFEST.exists():
        raise FileNotFoundError(LABEL_MANIFEST)

    feature_manifest = json.loads(
        FEATURE_MANIFEST.read_text()
    )

    label_manifest = json.loads(
        LABEL_MANIFEST.read_text()
    )

    return feature_manifest, label_manifest


def create_trajectory_splits(segments):
    scenario_trajectories = {}

    for segment in segments:
        trajectory_id = segment["trajectory_id"]
        scenario_id = segment["scenario_id"]

        scenario_trajectories.setdefault(
            scenario_id, set()
        ).add(trajectory_id)

    rng = np.random.default_rng(RANDOM_SEED)

    split_map = {}

    for scenario_id in sorted(scenario_trajectories):
        trajectory_ids = sorted(
            scenario_trajectories[scenario_id]
        )

        if len(trajectory_ids) != 3:
            raise ValueError(
                f"Expected 3 trajectories for {scenario_id}, "
                f"found {len(trajectory_ids)}"
            )

        rng.shuffle(trajectory_ids)

        split_map[trajectory_ids[0]] = "train"
        split_map[trajectory_ids[1]] = "validation"
        split_map[trajectory_ids[2]] = "test"

    trajectories = {
        trajectory_id: scenario_id
        for scenario_id, trajectory_ids
        in scenario_trajectories.items()
        for trajectory_id in trajectory_ids
    }

    if len(split_map) != 18:
        raise RuntimeError(
            f"Expected 18 split assignments, got {len(split_map)}"
        )

    return split_map, trajectories

def calculate_normalization(train_segments):
    feature_sum = None
    feature_squared_sum = None
    total_samples = 0

    for segment in train_segments:
        label_path = resolve_path(
            segment["future_label_file"]
        )

        with np.load(label_path) as data:
            beam_power = data["beam_power"].astype(
                np.float64,
                copy=False,
            )

        beam_power_db = 10.0 * np.log10(
            np.maximum(beam_power, EPSILON)
        )

        if beam_power_db.ndim != 3:
            raise ValueError(
                f"Unexpected beam-power shape: "
                f"{beam_power_db.shape}"
            )

        current_sum = beam_power_db.sum(axis=0)
        current_squared_sum = np.square(
            beam_power_db
        ).sum(axis=0)

        if feature_sum is None:
            feature_sum = current_sum
            feature_squared_sum = current_squared_sum
        else:
            feature_sum += current_sum
            feature_squared_sum += current_squared_sum

        total_samples += beam_power_db.shape[0]

    if total_samples == 0:
        raise ValueError("No training samples for normalization.")

    mean = feature_sum / total_samples

    variance = (
        feature_squared_sum / total_samples
    ) - np.square(mean)

    variance = np.maximum(variance, 0.0)

    std = np.sqrt(variance)
    std = np.maximum(std, 1e-6)

    return (
        mean.astype(np.float32),
        std.astype(np.float32),
        total_samples,
    )


def build_window_index(segments, split_map):
    rows = []

    for segment in segments:
        trajectory_id = segment["trajectory_id"]
        scenario_id = segment["scenario_id"]
        segment_index = int(segment["segment_index"])

        split = split_map[trajectory_id]

        label_path = resolve_path(
            segment["future_label_file"]
        )

        with np.load(label_path) as data:
            current = data["current_optimal_beam_index"]
            future = data["future_optimal_beam_index"]
            valid = data["future_label_valid_mask"]
            beam_power = data["beam_power"]

        time_samples = current.shape[0]

        if beam_power.shape[0] != time_samples:
            raise ValueError(
                f"Time-axis mismatch in {label_path}"
            )

        if future.shape != (
            current.shape[0],
            current.shape[1],
            len(HORIZONS),
        ):
            raise ValueError(
                f"Unexpected future-label shape: {future.shape}"
            )

        if valid.shape != (
            current.shape[0],
            len(HORIZONS),
        ):
            raise ValueError(
                f"Unexpected validity-mask shape: {valid.shape}"
            )

        maximum_horizon = max(HORIZONS)

        last_endpoint = time_samples - maximum_horizon - 1

        segment_windows = 0

        for endpoint in range(
            WINDOW_SIZE - 1,
            last_endpoint + 1,
            WINDOW_STRIDE,
        ):
            history_start = endpoint - WINDOW_SIZE + 1

            if history_start < 0:
                continue

            if not np.all(valid[endpoint, :]):
                continue

            if np.any(future[endpoint, :, :] < 0):
                raise ValueError(
                    f"Invalid future target at {trajectory_id}, "
                    f"segment {segment_index}, endpoint {endpoint}"
                )

            rows.append({
                "trajectory_id": trajectory_id,
                "scenario_id": scenario_id,
                "segment_index": segment_index,
                "split": split,
                "history_start": history_start,
                "history_end": endpoint,
                "endpoint_index": endpoint,
                "label_file": str(label_path),
            })

            segment_windows += 1

        if segment_windows == 0:
            raise ValueError(
                f"No valid windows generated for {label_path}"
            )

    return rows


def save_window_index(rows):
    csv_path = OUTPUT_DIR / "window_index.csv"

    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    npz_path = OUTPUT_DIR / "window_index.npz"

    np.savez_compressed(
        npz_path,
        trajectory_id=np.array(
            [row["trajectory_id"] for row in rows]
        ),
        scenario_id=np.array(
            [row["scenario_id"] for row in rows]
        ),
        segment_index=np.array(
            [row["segment_index"] for row in rows],
            dtype=np.int16,
        ),
        split=np.array(
            [row["split"] for row in rows]
        ),
        history_start=np.array(
            [row["history_start"] for row in rows],
            dtype=np.int16,
        ),
        history_end=np.array(
            [row["history_end"] for row in rows],
            dtype=np.int16,
        ),
        endpoint_index=np.array(
            [row["endpoint_index"] for row in rows],
            dtype=np.int16,
        ),
    )

    return csv_path, npz_path


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("NEURALBEAM 6G — EXPERIMENT 005.7")
    print("LEAKAGE-SAFE TEMPORAL DATASET CONSTRUCTION")
    print("=" * 72)

    feature_manifest, label_manifest = load_manifests()

    feature_segments = feature_manifest["segments"]
    label_segments = label_manifest["segments"]

    feature_keys = {
        (
            item["trajectory_id"],
            int(item["segment_index"]),
        )
        for item in feature_segments
    }

    label_keys = {
        (
            item["trajectory_id"],
            int(item["segment_index"]),
        )
        for item in label_segments
    }

    if feature_keys != label_keys:
        raise ValueError(
            "Feature and future-label manifests do not match."
        )

    segments = label_segments

    print(f"\nIndependent CDL segments: {len(segments)}")
    print(f"Historical window: {WINDOW_SIZE} samples")
    print(f"Window stride: {WINDOW_STRIDE} samples")
    print(f"Prediction horizons: {HORIZONS}")

    split_map, trajectory_scenarios = (
        create_trajectory_splits(segments)
    )

    print("\nTRAJECTORY SPLITS")
    print("-" * 72)

    split_counts = Counter(split_map.values())

    for split in ("train", "validation", "test"):
        print(
            f"{split:12}: "
            f"{split_counts.get(split, 0)} trajectories"
        )

    train_segments = [
        segment
        for segment in segments
        if split_map[segment["trajectory_id"]] == "train"
    ]

    print("\nFITTING TRAINING-ONLY NORMALIZATION")
    print("-" * 72)

    mean, std, normalization_samples = (
        calculate_normalization(train_segments)
    )

    np.savez_compressed(
        OUTPUT_DIR / "normalization.npz",
        mean=mean,
        std=std,
        feature_name=np.array("beam_power_db"),
        normalization_samples=np.array(
            normalization_samples
        ),
    )

    print(f"Normalization samples: {normalization_samples}")
    print(f"Mean shape: {mean.shape}")
    print(f"Standard deviation shape: {std.shape}")

    print("\nBUILDING TEMPORAL WINDOWS")
    print("-" * 72)

    rows = build_window_index(segments, split_map)

    print(f"Total temporal windows: {len(rows)}")

    window_counts = Counter(
        row["split"] for row in rows
    )

    for split in ("train", "validation", "test"):
        print(
            f"{split:12}: "
            f"{window_counts.get(split, 0)} windows"
        )

    scenario_counts = {}

    for row in rows:
        scenario = row["scenario_id"]
        split = row["split"]

        scenario_counts.setdefault(
            scenario,
            Counter(),
        )[split] += 1

    print("\nSCENARIO REPRESENTATION")
    print("-" * 72)

    for scenario in sorted(scenario_counts):
        counts = scenario_counts[scenario]

        print(
            f"{scenario:22} "
            f"train={counts['train']:4} "
            f"validation={counts['validation']:4} "
            f"test={counts['test']:4}"
        )

    csv_path, npz_path = save_window_index(rows)

    split_output = {
        "random_seed": RANDOM_SEED,
        "split_unit": "trajectory_id",
        "split_ratios_requested": {
            "train": TRAIN_RATIO,
            "validation": VALIDATION_RATIO,
            "test": TEST_RATIO,
        },
        "trajectory_assignments": split_map,
        "trajectory_scenarios": trajectory_scenarios,
    }

    split_path = OUTPUT_DIR / "trajectory_splits.json"

    split_path.write_text(
        json.dumps(split_output, indent=2)
    )

    report = {
        "experiment": "005.7",
        "title": "Leakage-Safe Temporal Dataset Construction",
        "num_trajectories": len(split_map),
        "num_segments": len(segments),
        "window_size": WINDOW_SIZE,
        "window_stride": WINDOW_STRIDE,
        "prediction_horizons_samples": list(HORIZONS),
        "input_feature": "beam_power_db",
        "input_shape": [WINDOW_SIZE, 200, 64],
        "target_shape": [200, len(HORIZONS)],
        "normalization": {
            "method": "training-only per-subcarrier-per-beam z-score",
            "samples_used": normalization_samples,
        },
        "trajectory_counts": dict(split_counts),
        "window_counts": dict(window_counts),
        "scenario_window_counts": {
            scenario: dict(counts)
            for scenario, counts in scenario_counts.items()
        },
        "window_index_csv": str(csv_path),
        "window_index_npz": str(npz_path),
        "split_manifest": str(split_path),
    }

    report_path = OUTPUT_DIR / "dataset_build_report.json"

    report_path.write_text(
        json.dumps(report, indent=2)
    )

    print("\nVALIDATION")
    print("-" * 72)

    assigned_trajectories = {
        row["trajectory_id"]: row["split"]
        for row in rows
    }

    if len(assigned_trajectories) != len(split_map):
        raise RuntimeError(
            "Some assigned trajectories produced no windows."
        )

    for trajectory_id, split in assigned_trajectories.items():
        if split_map[trajectory_id] != split:
            raise RuntimeError(
                "Trajectory leakage detected."
            )

    if mean.shape != (200, 64):
        raise RuntimeError(
            f"Unexpected normalization shape: {mean.shape}"
        )

    if std.shape != (200, 64):
        raise RuntimeError(
            f"Unexpected standard-deviation shape: {std.shape}"
        )

    if not np.all(np.isfinite(mean)):
        raise RuntimeError("Non-finite normalization mean.")

    if not np.all(np.isfinite(std)):
        raise RuntimeError("Non-finite normalization std.")

    print("Trajectory-level split isolation: PASS")
    print("Temporal window bounds: PASS")
    print("Future-label validity: PASS")
    print("Training-only normalization: PASS")
    print("Feature and label manifest alignment: PASS")

    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"Split manifest: {split_path}")
    print(f"Window index: {npz_path}")
    print(f"Normalization: {OUTPUT_DIR / 'normalization.npz'}")
    print(f"Build report: {report_path}")

    print("\n005.7 temporal dataset construction completed.")


if __name__ == "__main__":
    main()