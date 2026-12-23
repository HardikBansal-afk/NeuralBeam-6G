import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_DIR = PROJECT_ROOT / "data" / "mobility" / "future_labels"
MANIFEST_PATH = INPUT_DIR / "future_label_manifest.json"

OUTPUT_DIR = PROJECT_ROOT / "data" / "mobility" / "analysis_005_6"

HORIZONS = (10, 20, 50)
HORIZON_MS = (1.0, 2.0, 5.0)


def entropy_bits(counts):
    counts = np.asarray(counts, dtype=np.float64)
    counts = counts[counts > 0]

    if counts.size == 0:
        return 0.0

    probabilities = counts / counts.sum()
    return float(-np.sum(probabilities * np.log2(probabilities)))


def calculate_statistics(current, future, transition, valid_mask):
    current_valid = current[valid_mask].reshape(-1)
    future_valid = future[valid_mask].reshape(-1)
    transition_valid = transition[valid_mask].reshape(-1)

    counts = Counter(future_valid.tolist())

    total = int(future_valid.size)
    transitions = int(np.count_nonzero(transition_valid))

    if total == 0:
        raise ValueError("No valid labels available for analysis.")

    top_beam_count = max(counts.values())

    return {
        "valid_label_pairs": total,
        "transition_count": transitions,
        "transition_rate": transitions / total,
        "current_future_agreement": float(
            np.mean(current_valid == future_valid)
        ),
        "unique_future_beams": len(counts),
        "beam_entropy_bits": entropy_bits(list(counts.values())),
        "top_beam_fraction": top_beam_count / total,
        "beam_counts": dict(sorted(counts.items())),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Future-label manifest not found: {MANIFEST_PATH}"
        )

    manifest = json.loads(MANIFEST_PATH.read_text())
    segments = manifest["segments"]

    print("=" * 72)
    print("NEURALBEAM 6G — EXPERIMENT 005.6")
    print("DATASET DISTRIBUTION & TRANSITION ANALYSIS")
    print("=" * 72)

    print(f"\nFuture-label segments: {len(segments)}")
    print(f"Prediction horizons: {HORIZON_MS} ms")

    scenario_data = {}
    overall_data = {
        horizon: {
            "current": [],
            "future": [],
            "transition": [],
        }
        for horizon in range(len(HORIZONS))
    }

    segment_rows = []

    for segment_index, segment in enumerate(segments, start=1):
        label_path = Path(segment["future_label_file"])

        if not label_path.is_absolute():
            label_path = INPUT_DIR / label_path

        if not label_path.exists():
            raise FileNotFoundError(label_path)

        with np.load(label_path) as data:
            current = data["current_optimal_beam_index"]
            future = data["future_optimal_beam_index"]
            valid = data["future_label_valid_mask"]
            transition = data["beam_transition_target"]

        if future.shape != (
            current.shape[0],
            current.shape[1],
            len(HORIZONS),
        ):
            raise ValueError(
                f"Unexpected future-label shape in {label_path}: "
                f"{future.shape}"
            )

        scenario = segment["scenario_id"]

        if scenario not in scenario_data:
            scenario_data[scenario] = {
                horizon: {
                    "current": [],
                    "future": [],
                    "transition": [],
                }
                for horizon in range(len(HORIZONS))
            }

        for horizon_index in range(len(HORIZONS)):
            mask = valid[:, horizon_index]

            current_valid = current[mask]
            future_valid = future[mask, :, horizon_index]
            transition_valid = transition[mask, :, horizon_index]

            if np.any(future_valid < 0):
                raise ValueError(
                    f"Invalid future labels inside valid region: {label_path}"
                )

            if not np.array_equal(
                transition_valid,
                current_valid != future_valid,
            ):
                raise ValueError(
                    f"Transition target mismatch: {label_path}"
                )

            for destination in (
                scenario_data[scenario][horizon_index],
                overall_data[horizon_index],
            ):
                destination["current"].append(current_valid.reshape(-1))
                destination["future"].append(future_valid.reshape(-1))
                destination["transition"].append(
                    transition_valid.reshape(-1)
                )

        print(
            f"[{segment_index:02d}/{len(segments)}] "
            f"{segment['trajectory_id']} "
            f"segment={segment['segment_index']} PASS"
        )

    def combine(data):
        return {
            key: np.concatenate(values)
            for key, values in data.items()
        }

    summary_rows = []
    class_rows = []

    groups = {"overall": overall_data}

    for scenario, values in scenario_data.items():
        groups[scenario] = values

    for group_name, group in groups.items():
        for horizon_index, horizon in enumerate(HORIZONS):
            arrays = combine(group[horizon_index])

            stats = calculate_statistics(
                arrays["current"],
                arrays["future"],
                arrays["transition"],
                np.ones(arrays["future"].shape, dtype=bool),
            )

            row = {
                "group": group_name,
                "horizon_samples": horizon,
                "horizon_ms": HORIZON_MS[horizon_index],
                "valid_label_pairs": stats["valid_label_pairs"],
                "transition_count": stats["transition_count"],
                "transition_rate": stats["transition_rate"],
                "current_future_agreement": (
                    stats["current_future_agreement"]
                ),
                "unique_future_beams": stats["unique_future_beams"],
                "beam_entropy_bits": stats["beam_entropy_bits"],
                "top_beam_fraction": stats["top_beam_fraction"],
            }

            summary_rows.append(row)

            for beam, count in stats["beam_counts"].items():
                class_rows.append({
                    "group": group_name,
                    "horizon_ms": HORIZON_MS[horizon_index],
                    "beam_id": beam,
                    "count": count,
                    "fraction": count / stats["valid_label_pairs"],
                })

    summary_path = OUTPUT_DIR / "distribution_summary.csv"
    class_path = OUTPUT_DIR / "beam_class_distribution.csv"
    json_path = OUTPUT_DIR / "distribution_analysis.json"

    with summary_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(summary_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    with class_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(class_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(class_rows)

    result = {
        "experiment": "005.6",
        "title": "Dataset Distribution and Transition Analysis",
        "num_segments": len(segments),
        "horizons_samples": list(HORIZONS),
        "horizons_ms": list(HORIZON_MS),
        "summary": summary_rows,
        "class_distribution": class_rows,
    }

    json_path.write_text(json.dumps(result, indent=2))

    print("\n" + "=" * 72)
    print("OVERALL RESULTS")
    print("=" * 72)

    for row in summary_rows:
        if row["group"] != "overall":
            continue

        print(f"\nHorizon: {row['horizon_ms']} ms")
        print(f"Valid label pairs: {row['valid_label_pairs']:,}")
        print(f"Unique beams: {row['unique_future_beams']}")
        print(f"Transition rate: {row['transition_rate']:.6f}")
        print(
            "Current/future agreement: "
            f"{row['current_future_agreement']:.6f}"
        )
        print(f"Beam entropy: {row['beam_entropy_bits']:.4f} bits")
        print(f"Top beam fraction: {row['top_beam_fraction']:.4f}")

    print("\n" + "=" * 72)
    print("VALIDATION")
    print("=" * 72)

    print(f"Segments analysed: {len(segments)}")
    print("Future-label validity: PASS")
    print("Transition-target consistency: PASS")
    print("Distribution aggregation: PASS")

    print(f"\nSummary CSV: {summary_path}")
    print(f"Class distribution CSV: {class_path}")
    print(f"JSON report: {json_path}")

    print("\n005.6 dataset analysis completed.")


if __name__ == "__main__":
    main()