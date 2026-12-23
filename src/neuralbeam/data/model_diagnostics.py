import csv
import json
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import DataLoader

from neuralbeam.data.baseline_models import TemporalBeamMLP
from neuralbeam.data.baseline_training import (
    NeuralBeamDataset,
    calculate_metrics,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_DIR = (
    PROJECT_ROOT / "data/mobility/temporal_dataset_005_7"
)

RESULTS_DIR = (
    PROJECT_ROOT / "data/mobility/baseline_results_005_8"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data/mobility/diagnostics_005_9"
)

WINDOW_INDEX = DATASET_DIR / "window_index.csv"
NORMALIZATION = DATASET_DIR / "normalization.npz"
CHECKPOINT = RESULTS_DIR / "temporal_mlp.pt"

HORIZONS_MS = (1, 2, 5)
NUM_BEAMS = 64
BATCH_SIZE = 8


def load_rows():
    with WINDOW_INDEX.open() as file:
        return list(csv.DictReader(file))


def calculate_distribution(values):
    counts = np.bincount(
        values.reshape(-1),
        minlength=NUM_BEAMS,
    )

    total = counts.sum()

    probabilities = counts / max(total, 1)

    return {
        "unique_beams": int(np.count_nonzero(counts)),
        "dominant_beam": int(np.argmax(counts)),
        "dominant_fraction": float(probabilities.max()),
        "entropy_bits": float(
            -np.sum(
                probabilities[probabilities > 0]
                * np.log2(probabilities[probabilities > 0])
            )
        ),
        "counts": counts.tolist(),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("NEURALBEAM 6G — EXPERIMENT 005.9")
    print("MODEL FAILURE AND GENERALISATION DIAGNOSTICS")
    print("=" * 72)

    rows = load_rows()

    with np.load(NORMALIZATION) as data:
        mean = data["mean"]
        std = data["std"]

    dataset = NeuralBeamDataset(
        rows,
        mean,
        std,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    model = TemporalBeamMLP(
        history_length=checkpoint["history_length"],
        num_beams=checkpoint["num_beams"],
        num_horizons=checkpoint["num_horizons"],
        hidden_dim=checkpoint["hidden_dim"],
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    device = (
        torch.device("mps")
        if torch.backends.mps.is_available()
        else torch.device("cpu")
    )

    model.to(device)

    split_results = {}

    for split in ("train", "validation", "test"):
        split_rows = [
            row for row in rows
            if row["split"] == split
        ]

        split_dataset = NeuralBeamDataset(
            split_rows,
            mean,
            std,
        )

        split_loader = DataLoader(
            split_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        )

        targets = []
        predictions = []
        current_labels = []
        scenarios = []

        with torch.no_grad():
            for x, current, target in split_loader:
                logits = model(x.to(device))

                prediction = logits.argmax(dim=-1)

                targets.append(target.numpy())
                current_labels.append(current.numpy())
                predictions.append(
                    prediction.cpu().numpy()
                )

        targets = np.concatenate(targets)
        predictions = np.concatenate(predictions)
        current_labels = np.concatenate(current_labels)

        split_scenarios = [
            row["scenario_id"] for row in split_rows
        ]

        results = {
            "num_windows": len(split_rows),
            "horizons": {},
        }

        for horizon_index, horizon_ms in enumerate(HORIZONS_MS):
            true = targets[:, :, horizon_index]
            predicted = predictions[:, :, horizon_index]

            current = current_labels

            metrics = calculate_metrics(
                true,
                predicted,
                current,
            )

            actual_transition = true != current
            predicted_transition = predicted != current

            actual_rate = float(
                np.mean(actual_transition)
            )

            predicted_rate = float(
                np.mean(predicted_transition)
            )

            beam_distribution = calculate_distribution(
                predicted
            )

            results["horizons"][str(horizon_ms)] = {
                "metrics": metrics,
                "actual_transition_rate": actual_rate,
                "predicted_transition_rate": predicted_rate,
                "transition_rate_difference": (
                    predicted_rate - actual_rate
                ),
                "prediction_distribution": beam_distribution,
            }

            print(
                f"\n{split.upper()} | {horizon_ms} ms"
            )

            print(
                f"Accuracy: {metrics['accuracy']:.5f}"
            )

            print(
                f"Macro-F1: {metrics['macro_f1']:.5f}"
            )

            print(
                f"Actual transition rate: {actual_rate:.5f}"
            )

            print(
                f"Predicted transition rate: {predicted_rate:.5f}"
            )

            print(
                f"Unique predicted beams: "
                f"{beam_distribution['unique_beams']}"
            )

            print(
                f"Prediction entropy: "
                f"{beam_distribution['entropy_bits']:.4f}"
            )

        scenario_results = {}

        for scenario in sorted(set(split_scenarios)):
            indices = [
                index
                for index, value in enumerate(split_scenarios)
                if value == scenario
            ]

            scenario_results[scenario] = {}

            for horizon_index, horizon_ms in enumerate(
                HORIZONS_MS
            ):
                metrics = calculate_metrics(
                    targets[indices, :, horizon_index],
                    predictions[indices, :, horizon_index],
                    current_labels[indices],
                )

                scenario_results[scenario][str(horizon_ms)] = (
                    metrics
                )

        results["scenario_results"] = scenario_results

        split_results[split] = results

    output_path = OUTPUT_DIR / "diagnostic_report.json"

    output_path.write_text(
        json.dumps(split_results, indent=2)
    )

    print("\n" + "=" * 72)
    print("005.9 DIAGNOSTICS COMPLETED")
    print("=" * 72)

    print(f"Report: {output_path}")


if __name__ == "__main__":
    main()