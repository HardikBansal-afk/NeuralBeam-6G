import csv
import json
from collections import OrderedDict, Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from neuralbeam.data.baseline_models import TemporalBeamMLP


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_DIR = (
    PROJECT_ROOT / "data/mobility/temporal_dataset_005_7"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data/mobility/baseline_results_005_8"
)

WINDOW_INDEX_PATH = DATASET_DIR / "window_index.csv"
NORMALIZATION_PATH = DATASET_DIR / "normalization.npz"

HISTORY_LENGTH = 20
NUM_BEAMS = 64
NUM_SUBCARRIERS = 200
NUM_HORIZONS = 3

BATCH_SIZE = 8
EPOCHS = 30
LEARNING_RATE = 1e-3

RANDOM_SEED = 42

EPSILON = 1e-12


class NeuralBeamDataset(Dataset):

    def __init__(
        self,
        rows,
        normalization_mean,
        normalization_std,
        cache_size=3,
    ):
        self.rows = rows

        self.mean = torch.from_numpy(
            normalization_mean.astype(np.float32)
        )

        self.std = torch.from_numpy(
            normalization_std.astype(np.float32)
        )

        self.cache_size = cache_size
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.rows)

    def load_segment(self, path):
        if path in self.cache:
            self.cache.move_to_end(path)
            return self.cache[path]

        with np.load(path) as data:
            beam_power = data["beam_power"].copy()
            current_labels = (
                data["current_optimal_beam_index"].copy()
            )
            future_labels = (
                data["future_optimal_beam_index"].copy()
            )

        result = (
            beam_power,
            current_labels,
            future_labels,
        )

        self.cache[path] = result

        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)

        return result

    def __getitem__(self, index):
        row = self.rows[index]

        path = row["label_file"]

        beam_power, current_labels, future_labels = (
            self.load_segment(path)
        )

        start = int(row["history_start"])
        end = int(row["history_end"])
        endpoint = int(row["endpoint_index"])

        if end - start + 1 != HISTORY_LENGTH:
            raise ValueError("Incorrect temporal window length.")

        power_window = beam_power[start:end + 1]

        power_db = 10.0 * np.log10(
            np.maximum(power_window, EPSILON)
        )

        power_db = (
            power_db - self.mean.numpy()[None, :, :]
        ) / self.std.numpy()[None, :, :]

        x = torch.from_numpy(
            power_db.astype(np.float32)
        )

        current = torch.from_numpy(
            current_labels[endpoint].astype(np.int64)
        )

        target = torch.from_numpy(
            future_labels[endpoint].astype(np.int64)
        )

        if target.shape != (NUM_SUBCARRIERS, NUM_HORIZONS):
            raise ValueError(
                f"Unexpected target shape: {target.shape}"
            )

        if torch.any(target < 0) or torch.any(target >= NUM_BEAMS):
            raise ValueError("Invalid target beam index.")

        return x, current, target


def load_rows():
    with WINDOW_INDEX_PATH.open() as file:
        return list(csv.DictReader(file))


def calculate_macro_f1(y_true, y_pred):
    scores = []

    classes = np.unique(
        np.concatenate([y_true, y_pred])
    )

    for class_id in classes:
        true_positive = np.sum(
            (y_true == class_id) & (y_pred == class_id)
        )

        false_positive = np.sum(
            (y_true != class_id) & (y_pred == class_id)
        )

        false_negative = np.sum(
            (y_true == class_id) & (y_pred != class_id)
        )

        denominator = (
            2 * true_positive
            + false_positive
            + false_negative
        )

        score = (
            2 * true_positive / denominator
            if denominator > 0
            else 0.0
        )

        scores.append(score)

    return float(np.mean(scores))


def calculate_metrics(target, prediction, current):
    target = target.reshape(-1)
    prediction = prediction.reshape(-1)
    current = current.reshape(-1)

    accuracy = float(
        np.mean(target == prediction)
    )

    macro_f1 = calculate_macro_f1(
        target,
        prediction,
    )

    true_transition = target != current
    predicted_transition = prediction != current

    tp = np.sum(true_transition & predicted_transition)
    fp = np.sum(~true_transition & predicted_transition)
    fn = np.sum(true_transition & ~predicted_transition)

    precision = (
        float(tp / (tp + fp))
        if tp + fp > 0
        else 0.0
    )

    recall = (
        float(tp / (tp + fn))
        if tp + fn > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "transition_precision": precision,
        "transition_recall": recall,
        "transition_f1": f1,
    }


def collect_predictions(model, loader, device):
    model.eval()

    all_targets = []
    all_current = []
    all_predictions = []

    with torch.no_grad():
        for x, current, target in loader:
            x = x.to(device)

            logits = model(x)

            prediction = logits.argmax(dim=-1)

            all_targets.append(target.numpy())
            all_current.append(current.numpy())
            all_predictions.append(
                prediction.cpu().numpy()
            )

    return (
        np.concatenate(all_targets),
        np.concatenate(all_predictions),
        np.concatenate(all_current),
    )


def evaluate_baselines(
    train_loader,
    validation_loader,
    test_loader,
):
    train_targets = []
    train_current = []

    for _, current, target in train_loader:
        train_targets.append(target.numpy())
        train_current.append(current.numpy())

    train_targets = np.concatenate(train_targets)
    train_current = np.concatenate(train_current)

    train_counts = np.zeros(
        (NUM_SUBCARRIERS, NUM_HORIZONS, NUM_BEAMS),
        dtype=np.int64,
    )

    for beam in range(NUM_BEAMS):
        train_counts[:, :, beam] = np.sum(
            train_targets == beam,
            axis=0,
        )

    most_frequent = train_counts.argmax(axis=-1)

    results = {}

    for split_name, loader in (
        ("validation", validation_loader),
        ("test", test_loader),
    ):
        targets = []
        currents = []

        for _, current, target in loader:
            targets.append(target.numpy())
            currents.append(current.numpy())

        targets = np.concatenate(targets)
        currents = np.concatenate(currents)

        persistence_prediction = np.repeat(
            currents[:, :, None],
            NUM_HORIZONS,
            axis=2,
        )

        majority_prediction = np.broadcast_to(
            most_frequent[None, :, :],
            targets.shape,
        )

        results[split_name] = {
            "persistence": [
                calculate_metrics(
                    targets[:, :, horizon],
                    persistence_prediction[:, :, horizon],
                    currents,
                )
                for horizon in range(NUM_HORIZONS)
            ],
            "most_frequent": [
                calculate_metrics(
                    targets[:, :, horizon],
                    majority_prediction[:, :, horizon],
                    currents,
                )
                for horizon in range(NUM_HORIZONS)
            ],
        }

    return results


def train_model(
    model,
    train_loader,
    validation_loader,
    device,
):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    criterion = nn.CrossEntropyLoss()

    best_validation_loss = float("inf")
    best_state = None

    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()

        training_losses = []

        for x, _, target in train_loader:
            x = x.to(device)
            target = target.to(device)

            optimizer.zero_grad()

            logits = model(x)

            loss = criterion(
                logits.reshape(-1, NUM_BEAMS),
                target.reshape(-1),
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            training_losses.append(loss.item())

        model.eval()

        validation_losses = []

        with torch.no_grad():
            for x, _, target in validation_loader:
                x = x.to(device)
                target = target.to(device)

                logits = model(x)

                loss = criterion(
                    logits.reshape(-1, NUM_BEAMS),
                    target.reshape(-1),
                )

                validation_losses.append(loss.item())

        train_loss = float(np.mean(training_losses))
        validation_loss = float(
            np.mean(validation_losses)
        )

        history.append({
            "epoch": epoch,
            "training_loss": train_loss,
            "validation_loss": validation_loss,
        })

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train_loss={train_loss:.5f} | "
            f"validation_loss={validation_loss:.5f}"
        )

    if best_state is None:
        raise RuntimeError("Model training did not produce a checkpoint.")

    model.load_state_dict(best_state)

    return model, history


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("=" * 72)
    print("NEURALBEAM 6G — EXPERIMENT 005.8")
    print("PYTORCH DATASET AND BASELINE MODEL EVALUATION")
    print("=" * 72)

    print(f"\nDevice: {device}")

    rows = load_rows()

    train_rows = [
        row for row in rows
        if row["split"] == "train"
    ]

    validation_rows = [
        row for row in rows
        if row["split"] == "validation"
    ]

    test_rows = [
        row for row in rows
        if row["split"] == "test"
    ]

    print("\nWINDOW COUNTS")
    print("-" * 72)

    print(f"Training: {len(train_rows)}")
    print(f"Validation: {len(validation_rows)}")
    print(f"Testing: {len(test_rows)}")

    with np.load(NORMALIZATION_PATH) as data:
        mean = data["mean"]
        std = data["std"]

    train_dataset = NeuralBeamDataset(
        train_rows,
        mean,
        std,
    )

    validation_dataset = NeuralBeamDataset(
        validation_rows,
        mean,
        std,
    )

    test_dataset = NeuralBeamDataset(
        test_rows,
        mean,
        std,
    )

    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    x, current, target = train_dataset[0]

    print("\nDATASET SHAPE VALIDATION")
    print("-" * 72)

    print(f"Input: {tuple(x.shape)}")
    print(f"Current labels: {tuple(current.shape)}")
    print(f"Future targets: {tuple(target.shape)}")

    if tuple(x.shape) != (20, 200, 64):
        raise RuntimeError("Incorrect model input shape.")

    if tuple(target.shape) != (200, 3):
        raise RuntimeError("Incorrect target shape.")

    print("PyTorch dataset validation: PASS")

    print("\nBASELINE EVALUATION")
    print("-" * 72)

    baseline_results = evaluate_baselines(
        train_loader,
        validation_loader,
        test_loader,
    )

    for split_name, split_results in baseline_results.items():
        print(f"\n{split_name.upper()}")

        for baseline_name, horizon_results in split_results.items():
            print(f"\n{baseline_name}")

            for horizon_index, metrics in enumerate(horizon_results):
                print(
                    f"{(1, 2, 5)[horizon_index]} ms | "
                    f"accuracy={metrics['accuracy']:.5f} | "
                    f"macro_f1={metrics['macro_f1']:.5f} | "
                    f"transition_f1={metrics['transition_f1']:.5f}"
                )

    print("\nTRAINING TEMPORAL MLP")
    print("-" * 72)

    model = TemporalBeamMLP().to(device)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Trainable parameters: {parameter_count:,}")

    model, training_history = train_model(
        model,
        train_loader,
        validation_loader,
        device,
    )

    test_targets, test_predictions, test_current = (
        collect_predictions(
            model,
            test_loader,
            device,
        )
    )

    neural_results = []

    print("\nNEURAL MODEL TEST RESULTS")
    print("-" * 72)

    for horizon_index, horizon_ms in enumerate((1, 2, 5)):
        metrics = calculate_metrics(
            test_targets[:, :, horizon_index],
            test_predictions[:, :, horizon_index],
            test_current,
        )

        neural_results.append(metrics)

        print(
            f"{horizon_ms} ms | "
            f"accuracy={metrics['accuracy']:.5f} | "
            f"macro_f1={metrics['macro_f1']:.5f} | "
            f"transition_precision={metrics['transition_precision']:.5f} | "
            f"transition_recall={metrics['transition_recall']:.5f} | "
            f"transition_f1={metrics['transition_f1']:.5f}"
        )

    checkpoint_path = OUTPUT_DIR / "temporal_mlp.pt"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "history_length": HISTORY_LENGTH,
            "num_beams": NUM_BEAMS,
            "num_horizons": NUM_HORIZONS,
            "hidden_dim": 128,
            "prediction_horizons_ms": [1, 2, 5],
        },
        checkpoint_path,
    )

    report = {
        "experiment": "005.8",
        "title": "PyTorch Dataset and Baseline Model Evaluation",
        "device": str(device),
        "window_counts": {
            "train": len(train_rows),
            "validation": len(validation_rows),
            "test": len(test_rows),
        },
        "model": {
            "architecture": "TemporalBeamMLP",
            "parameters": parameter_count,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
        },
        "baseline_results": baseline_results,
        "neural_test_results": neural_results,
        "training_history": training_history,
        "checkpoint": str(checkpoint_path),
    }

    report_path = OUTPUT_DIR / "baseline_report.json"

    report_path.write_text(
        json.dumps(report, indent=2)
    )

    print("\nOUTPUTS")
    print("-" * 72)

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Report: {report_path}")

    print("\n005.8 baseline evaluation completed.")


if __name__ == "__main__":
    main()