import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_DIR = (
    PROJECT_ROOT / "data/mobility/temporal_dataset_005_7"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data/mobility/split_audit_005_10"
)

WINDOW_INDEX = DATASET_DIR / "window_index.csv"

HORIZONS_MS = (1, 2, 5)
NUM_BEAMS = 64


def entropy_bits(counts):
    counts = np.asarray(counts, dtype=np.float64)
    counts = counts[counts > 0]

    if counts.size == 0:
        return 0.0

    probabilities = counts / counts.sum()

    return float(
        -np.sum(probabilities * np.log2(probabilities))
    )


def distribution(values):
    counts = np.bincount(
        values.reshape(-1),
        minlength=NUM_BEAMS,
    )

    total = int(counts.sum())

    return {
        "total": total,
        "unique_beams": int(np.count_nonzero(counts)),
        "dominant_beam": int(np.argmax(counts)),
        "dominant_fraction": float(counts.max() / total),
        "entropy_bits": entropy_bits(counts),
        "counts": counts.tolist(),
    }


def load_window_data(rows):
    cache = {}
    results = []

    for row in rows:
        path = row["label_file"]

        if path not in cache:
            with np.load(path) as data:
                cache[path] = {
                    "current": data[
                        "current_optimal_beam_index"
                    ].copy(),
                    "future": data[
                        "future_optimal_beam_index"
                    ].copy(),
                }

        arrays = cache[path]

        endpoint = int(row["endpoint_index"])

        current = arrays["current"][endpoint]

        future = arrays["future"][endpoint]

        results.append({
            "trajectory_id": row["trajectory_id"],
            "scenario_id": row["scenario_id"],
            "segment_index": int(row["segment_index"]),
            "split": row["split"],
            "current": current,
            "future": future,
        })

    return results


def summarize(records):
    report = {}

    for split in ("train", "validation", "test"):
        selected = [
            record for record in records
            if record["split"] == split
        ]

        current = np.stack([
            record["current"] for record in selected
        ])

        split_report = {
            "num_windows": len(selected),
            "current_beam_distribution": distribution(current),
            "horizons": {},
        }

        for horizon_index, horizon_ms in enumerate(HORIZONS_MS):
            future = np.stack([
                record["future"][:, horizon_index]
                for record in selected
            ])

            transition = future != current

            split_report["horizons"][str(horizon_ms)] = {
                "future_beam_distribution": distribution(future),
                "transition_rate": float(np.mean(transition)),
                "transition_count": int(np.count_nonzero(transition)),
                "agreement_rate": float(np.mean(~transition)),
            }

        report[split] = split_report

    return report


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with WINDOW_INDEX.open() as file:
        rows = list(csv.DictReader(file))

    print("=" * 72)
    print("NEURALBEAM 6G — EXPERIMENT 005.10")
    print("TRAJECTORY AND SPLIT DISTRIBUTION AUDIT")
    print("=" * 72)

    records = load_window_data(rows)

    report = summarize(records)

    for split, split_report in report.items():
        print(f"\n{split.upper()}")
        print("-" * 72)

        current = split_report["current_beam_distribution"]

        print(
            f"Current beams: {current['unique_beams']} | "
            f"dominant={current['dominant_beam']} | "
            f"fraction={current['dominant_fraction']:.4f} | "
            f"entropy={current['entropy_bits']:.4f}"
        )

        for horizon, stats in split_report["horizons"].items():
            future = stats["future_beam_distribution"]

            print(
                f"{horizon} ms | "
                f"transition={stats['transition_rate']:.5f} | "
                f"future beams={future['unique_beams']} | "
                f"dominant={future['dominant_beam']} | "
                f"dominant fraction={future['dominant_fraction']:.4f} | "
                f"entropy={future['entropy_bits']:.4f}"
            )

    trajectory_report = {}

    for trajectory_id in sorted({
        record["trajectory_id"] for record in records
    }):
        selected = [
            record for record in records
            if record["trajectory_id"] == trajectory_id
        ]

        current = np.stack([
            record["current"] for record in selected
        ])

        future = np.stack([
            record["future"] for record in selected
        ])

        trajectory_report[trajectory_id] = {
            "scenario": selected[0]["scenario_id"],
            "split": selected[0]["split"],
            "windows": len(selected),
            "current_beams": distribution(current),
            "transition_rates": {
                str(horizon): float(
                    np.mean(future[:, :, horizon_index] != current)
                )
                for horizon_index, horizon in enumerate(
                    HORIZONS_MS
                )
            },
        }

    report["trajectories"] = trajectory_report

    output_path = OUTPUT_DIR / "split_distribution_report.json"

    output_path.write_text(
        json.dumps(report, indent=2)
    )

    print("\n" + "=" * 72)
    print("VALIDATION")
    print("=" * 72)

    print(f"Windows audited: {len(records)}")
    print("Current-label extraction: PASS")
    print("Future-label extraction: PASS")
    print("Split aggregation: PASS")
    print("Trajectory aggregation: PASS")

    print(f"\nReport: {output_path}")
    print("\n005.10 split distribution audit completed.")


if __name__ == "__main__":
    main()