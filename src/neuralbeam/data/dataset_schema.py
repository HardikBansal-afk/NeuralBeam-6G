from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True)
class DatasetConfig:
    schema_version: str = SCHEMA_VERSION
    carrier_frequency_hz: float = 3.5e9
    channel_model: str = "3GPP CDL-A"
    link_direction: str = "downlink"

    num_tx_antennas: int = 64
    num_active_subcarriers: int = 200
    num_candidate_beams: int = 64

    subcarrier_spacing_hz: float = 15e3
    channel_sampling_frequency_hz: float = 10e3
    delay_spread_s: float = 100e-9
    antenna_spacing_wavelengths: float = 0.5

    # The initial release stores each trajectory as one independent file.
    storage_format: str = "NPZ"
    complex_channel_dtype: str = "complex64"
    floating_dtype: str = "float32"
    beam_index_dtype: str = "int16"

    # Prediction targets are future offsets measured in time samples.
    # At 10 kHz, 10/20/50 samples correspond to 1/2/5 ms.
    prediction_horizons_samples: tuple[int, ...] = (10, 20, 50)

    def validate(self) -> None:
        if self.num_tx_antennas <= 0:
            raise ValueError("num_tx_antennas must be positive.")
        if self.num_active_subcarriers <= 0:
            raise ValueError("num_active_subcarriers must be positive.")
        if self.num_candidate_beams <= 1:
            raise ValueError("num_candidate_beams must exceed one.")
        if self.subcarrier_spacing_hz <= 0:
            raise ValueError("subcarrier_spacing_hz must be positive.")
        if self.channel_sampling_frequency_hz <= 0:
            raise ValueError("channel_sampling_frequency_hz must be positive.")
        if not self.prediction_horizons_samples:
            raise ValueError("At least one prediction horizon is required.")
        if any(h <= 0 for h in self.prediction_horizons_samples):
            raise ValueError("Prediction horizons must be positive.")
        if tuple(sorted(set(self.prediction_horizons_samples))) != (
            self.prediction_horizons_samples
        ):
            raise ValueError("Prediction horizons must be sorted and unique.")


@dataclass(frozen=True)
class TrajectoryMetadata:
    trajectory_id: str
    scenario_id: str
    random_seed: int
    user_speed_mps: float
    duration_s: float
    num_time_samples: int
    split: str
    channel_model: str = "3GPP CDL-A"
    link_direction: str = "downlink"

    def validate(self) -> None:
        if not self.trajectory_id:
            raise ValueError("trajectory_id cannot be empty.")
        if not self.scenario_id:
            raise ValueError("scenario_id cannot be empty.")
        if self.user_speed_mps < 0:
            raise ValueError("user_speed_mps cannot be negative.")
        if self.duration_s <= 0:
            raise ValueError("duration_s must be positive.")
        if self.num_time_samples <= 0:
            raise ValueError("num_time_samples must be positive.")
        if self.split not in {"train", "validation", "test"}:
            raise ValueError("split must be train, validation, or test.")


def build_frequency_grid(
    num_active_subcarriers: int = 200,
    subcarrier_spacing_hz: float = 15e3,
) -> np.ndarray:
    """Return symmetric active subcarriers with DC excluded."""
    if num_active_subcarriers % 2 != 0:
        raise ValueError("This schema currently requires an even subcarrier count.")

    half = num_active_subcarriers // 2
    indices = np.concatenate(
        (np.arange(-half, 0), np.arange(1, half + 1))
    )
    frequencies = indices.astype(np.float64) * subcarrier_spacing_hz

    if frequencies.size != num_active_subcarriers:
        raise AssertionError("Frequency-grid size mismatch.")
    if np.any(frequencies == 0):
        raise AssertionError("DC unexpectedly included.")

    return frequencies


def expected_shapes(
    config: DatasetConfig,
    num_time_samples: int,
) -> dict[str, tuple[int, ...]]:
    t = num_time_samples
    a = config.num_tx_antennas
    k = config.num_active_subcarriers
    b = config.num_candidate_beams

    return {
        "channel_frequency_response": (t, a, k),
        "beam_power": (t, k, b),
        "beam_power_db": (t, k, b),
        "optimal_beam_index": (t, k),
        "optimal_beam_power": (t, k),
        "user_speed_mps": (t,),
        "timestamp_s": (t,),
    }


def validate_trajectory_arrays(
    arrays: dict[str, np.ndarray],
    metadata: TrajectoryMetadata,
    config: DatasetConfig,
) -> dict[str, Any]:
    """
    Validate one trajectory's stored arrays and return a compact report.

    beam_power axis order is [time, subcarrier, beam].
    optimal_beam_index is the per-time, per-subcarrier oracle label.
    """
    config.validate()
    metadata.validate()

    required = {
        "channel_frequency_response",
        "beam_power",
        "beam_power_db",
        "optimal_beam_index",
        "optimal_beam_power",
        "user_speed_mps",
        "timestamp_s",
    }

    missing = sorted(required - set(arrays))
    if missing:
        raise ValueError(f"Missing required arrays: {missing}")

    shapes = expected_shapes(config, metadata.num_time_samples)
    for name, expected in shapes.items():
        actual = tuple(np.asarray(arrays[name]).shape)
        if actual != expected:
            raise ValueError(
                f"{name} shape mismatch: got {actual}, expected {expected}"
            )

    channel = np.asarray(arrays["channel_frequency_response"])
    power = np.asarray(arrays["beam_power"])
    power_db = np.asarray(arrays["beam_power_db"])
    beam_index = np.asarray(arrays["optimal_beam_index"])
    optimal_power = np.asarray(arrays["optimal_beam_power"])
    speed = np.asarray(arrays["user_speed_mps"])
    timestamps = np.asarray(arrays["timestamp_s"])

    if not np.iscomplexobj(channel):
        raise ValueError("channel_frequency_response must be complex.")
    if not np.isfinite(channel.real).all() or not np.isfinite(channel.imag).all():
        raise ValueError("Channel response contains non-finite values.")

    for name, value in (
        ("beam_power", power),
        ("beam_power_db", power_db),
        ("optimal_beam_power", optimal_power),
        ("user_speed_mps", speed),
        ("timestamp_s", timestamps),
    ):
        if not np.isfinite(value).all():
            raise ValueError(f"{name} contains non-finite values.")

    if np.any(power < 0):
        raise ValueError("Linear beam power cannot be negative.")

    if np.any(beam_index < 0) or np.any(
        beam_index >= config.num_candidate_beams
    ):
        raise ValueError("Optimal beam index is outside the codebook range.")

    if not np.allclose(
        optimal_power,
        np.max(power, axis=-1),
        rtol=1e-5,
        atol=1e-7,
    ):
        raise ValueError(
            "optimal_beam_power does not match max(beam_power, axis=-1)."
        )

    expected_index = np.argmax(power, axis=-1)
    if not np.array_equal(beam_index, expected_index):
        raise ValueError(
            "optimal_beam_index does not match argmax(beam_power, axis=-1)."
        )

    if np.any(speed < 0):
        raise ValueError("User speed cannot be negative.")

    if metadata.num_time_samples > 1:
        if not np.all(np.diff(timestamps) > 0):
            raise ValueError("timestamps_s must be strictly increasing.")

    return {
        "valid": True,
        "trajectory_id": metadata.trajectory_id,
        "split": metadata.split,
        "num_time_samples": metadata.num_time_samples,
        "channel_shape": list(channel.shape),
        "beam_power_shape": list(power.shape),
        "optimal_beam_index_shape": list(beam_index.shape),
        "num_unique_optimal_beams": int(np.unique(beam_index).size),
        "speed_min_mps": float(np.min(speed)),
        "speed_max_mps": float(np.max(speed)),
    }


def build_schema_document(config: DatasetConfig) -> dict[str, Any]:
    config.validate()
    frequencies = build_frequency_grid(
        config.num_active_subcarriers,
        config.subcarrier_spacing_hz,
    )

    return {
        "dataset_name": "NeuralBeam-6G Mobility-Aware Beam Management Dataset",
        "schema_version": config.schema_version,
        "status": "SCHEMA_DEFINED_GENERATION_NOT_YET_RUN",
        "configuration": asdict(config),
        "axis_conventions": {
            "channel_frequency_response": ["time", "tx_antenna", "subcarrier"],
            "beam_power": ["time", "subcarrier", "beam"],
            "beam_power_db": ["time", "subcarrier", "beam"],
            "optimal_beam_index": ["time", "subcarrier"],
            "optimal_beam_power": ["time", "subcarrier"],
            "user_speed_mps": ["time"],
            "timestamp_s": ["time"],
        },
        "frequency_grid": {
            "num_active_subcarriers": int(frequencies.size),
            "dc_excluded": True,
            "minimum_frequency_hz": float(frequencies.min()),
            "maximum_frequency_hz": float(frequencies.max()),
            "subcarrier_spacing_hz": config.subcarrier_spacing_hz,
        },
        "prediction_targets": {
            "target_name": "future_optimal_beam_index",
            "horizons_samples": list(config.prediction_horizons_samples),
            "horizons_ms": [
                1000.0 * h / config.channel_sampling_frequency_hz
                for h in config.prediction_horizons_samples
            ],
            "label_source": (
                "Per-subcarrier argmax over the 64 candidate beam powers."
            ),
        },
        "data_splitting_policy": {
            "unit": "trajectory_or_scenario",
            "recommended_split": {
                "train": 0.70,
                "validation": 0.15,
                "test": 0.15,
            },
            "rule": (
                "Split by independent trajectory/scenario before creating "
                "overlapping windows. Never randomly split adjacent windows "
                "from the same trajectory across train and test."
            ),
        },
        "important_methodological_notes": [
            "The per-subcarrier oracle beam is a supervised reference label, "
            "not necessarily a physically deployable single-RF-chain policy.",
            "Future labels must be created by shifting the optimal-beam "
            "sequence by the requested prediction horizon.",
            "Input windows must end strictly before their prediction targets.",
            "Fit normalizers on training trajectories only.",
            "Keep raw complex channel response separate from derived features.",
            "Store random seeds and scenario metadata for reproducibility.",
            "Do not interpret uncalibrated beam indices as physical angles.",
        ],
    }


def main() -> None:
    config = DatasetConfig()
    schema = build_schema_document(config)

    output_dir = Path("data") / "schema"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "neuralbeam_dataset_schema_v1.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(schema, file, indent=2)

    print("=" * 72)
    print("NEURALBEAM 6G — EXPERIMENT 005.1")
    print("MOBILITY-AWARE DATASET SCHEMA")
    print("=" * 72)
    print("Schema version:", config.schema_version)
    print("Channel model:", config.channel_model)
    print("Antennas:", config.num_tx_antennas)
    print("Active subcarriers:", config.num_active_subcarriers)
    print("Candidate beams:", config.num_candidate_beams)
    print("Prediction horizons (samples):", config.prediction_horizons_samples)
    print(
        "Prediction horizons (ms):",
        schema["prediction_targets"]["horizons_ms"],
    )
    print("Frequency grid: PASS")
    print("Schema validation: PASS")
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
