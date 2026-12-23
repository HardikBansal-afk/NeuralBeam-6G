from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sionna.phy.channel.tr38901 import AntennaArray, CDL


PROJECT_ROOT = Path.cwd()
TRAJECTORY_DIR = PROJECT_ROOT / "data" / "mobility" / "trajectories"
OUTPUT_DIR = PROJECT_ROOT / "data" / "mobility" / "cdl_segments"

CARRIER_FREQUENCY_HZ = 3.5e9
DELAY_SPREAD_S = 100e-9
CHANNEL_SAMPLING_HZ = 10e3
NUM_CHANNEL_TIME_STEPS = 200
NUM_TX_ANTENNAS = 64
NUM_SEGMENTS_PER_TRAJECTORY = 3
RANDOM_SEED = 503
SPEED_OF_LIGHT = 299792458.0


def load_trajectory(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        required = {
            "timestamp_s",
            "position_xy_m",
            "velocity_xy_mps",
            "speed_mps",
            "heading_rad",
        }
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"{path.name} is missing arrays: {sorted(missing)}")
        return {name: data[name].copy() for name in required}


def make_arrays() -> tuple[AntennaArray, AntennaArray]:
    bs_array = AntennaArray(
        num_rows=1,
        num_cols=NUM_TX_ANTENNAS,
        polarization="single",
        polarization_type="V",
        antenna_pattern="38.901",
        carrier_frequency=CARRIER_FREQUENCY_HZ,
        horizontal_spacing=0.5,
        device="cpu",
    )

    ut_array = AntennaArray(
        num_rows=1,
        num_cols=1,
        polarization="single",
        polarization_type="V",
        antenna_pattern="38.901",
        carrier_frequency=CARRIER_FREQUENCY_HZ,
        horizontal_spacing=0.5,
        device="cpu",
    )

    positions = bs_array.ant_pos
    if isinstance(positions, torch.Tensor):
        positions = positions.detach().cpu().numpy()
    positions = np.asarray(positions, dtype=np.float64)

    wavelength = SPEED_OF_LIGHT / CARRIER_FREQUENCY_HZ
    spans = np.ptp(positions, axis=0)
    axis = int(np.argmax(spans))
    positions_lambda = positions / wavelength
    spacing = np.diff(np.sort(positions_lambda[:, axis]))

    if not np.allclose(spacing, 0.5, atol=1e-5):
        raise RuntimeError(
            "BS array spacing check failed: "
            f"expected 0.5 lambda, observed {spacing}"
        )

    return bs_array, ut_array


def segment_bounds(num_samples: int, num_segments: int) -> list[tuple[int, int]]:
    edges = np.linspace(0, num_samples, num_segments + 1, dtype=int)
    bounds = []
    for index in range(num_segments):
        start = int(edges[index])
        end = int(edges[index + 1])
        if end - start < 2:
            raise ValueError("Trajectory segment is too short.")
        bounds.append((start, end))
    return bounds


def representative_velocity(
    velocity_xy: np.ndarray,
    start: int,
    end: int,
) -> np.ndarray:
    segment_velocity = np.mean(velocity_xy[start:end], axis=0)
    velocity_3d = np.array(
        [segment_velocity[0], segment_velocity[1], 0.0],
        dtype=np.float32,
    )

    if not np.isfinite(velocity_3d).all():
        raise ValueError("Segment velocity contains non-finite values.")

    return velocity_3d


def generate_segment(
    trajectory_id: str,
    scenario_id: str,
    segment_index: int,
    timestamps: np.ndarray,
    positions: np.ndarray,
    velocity_xy: np.ndarray,
    speeds: np.ndarray,
    start: int,
    end: int,
    bs_array: AntennaArray,
    ut_array: AntennaArray,
    seed: int,
) -> dict:
    velocity_3d = representative_velocity(velocity_xy, start, end)
    effective_speed = float(np.linalg.norm(velocity_3d))
    if effective_speed > 30.0 + 1e-4:
        raise ValueError(f"Speed exceeds 30 m/s: {effective_speed}")

    torch.manual_seed(seed)
    np.random.seed(seed)

    ut_velocity = torch.tensor(velocity_3d, dtype=torch.float32)

    cdl = CDL(
        model="A",
        delay_spread=DELAY_SPREAD_S,
        carrier_frequency=CARRIER_FREQUENCY_HZ,
        ut_array=ut_array,
        bs_array=bs_array,
        direction="downlink",
        ut_velocity=ut_velocity,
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
        1, 1, 1, 1, NUM_TX_ANTENNAS, 23, NUM_CHANNEL_TIME_STEPS
    )
    expected_tau_shape = (1, 1, 1, 23)

    if h_np.shape != expected_h_shape:
        raise RuntimeError(
            f"Unexpected h shape {h_np.shape}; expected {expected_h_shape}"
        )
    if tau_np.shape != expected_tau_shape:
        raise RuntimeError(
            f"Unexpected tau shape {tau_np.shape}; expected {expected_tau_shape}"
        )
    if not np.isfinite(h_np.real).all() or not np.isfinite(h_np.imag).all():
        raise RuntimeError("Channel coefficients contain non-finite values.")
    if not np.isfinite(tau_np).all():
        raise RuntimeError("Path delays contain non-finite values.")

    return {
        "h": h_np.astype(np.complex64, copy=False),
        "tau": tau_np.astype(np.float32, copy=False),
        "metadata": {
            "trajectory_id": trajectory_id,
            "scenario_id": scenario_id,
            "segment_index": segment_index,
            "trajectory_start_sample": start,
            "trajectory_end_sample_exclusive": end,
            "trajectory_segment_start_s": float(timestamps[start]),
            "trajectory_segment_end_s": float(timestamps[end - 1]),
            "segment_mean_speed_mps": float(np.mean(speeds[start:end])),
            "segment_representative_velocity_xy_mps": velocity_3d[:2].tolist(),
            "segment_representative_speed_mps": effective_speed,
            "segment_start_position_xy_m": positions[start].tolist(),
            "segment_end_position_xy_m": positions[end - 1].tolist(),
            "channel_sampling_frequency_hz": CHANNEL_SAMPLING_HZ,
            "channel_time_steps": NUM_CHANNEL_TIME_STEPS,
            "channel_duration_s": (
                NUM_CHANNEL_TIME_STEPS / CHANNEL_SAMPLING_HZ
            ),
            "channel_model": "CDL-A",
            "link_direction": "downlink",
            "random_seed": seed,
            "velocity_model": (
                "Constant representative 3D UT velocity per CDL realization; "
                "not a continuously time-varying trajectory within the call."
            ),
        },
    }


def main() -> None:
    if not TRAJECTORY_DIR.exists():
        raise FileNotFoundError(
            f"Trajectory directory not found: {TRAJECTORY_DIR}. "
            "Run experiment 005.2 first."
        )

    trajectory_files = sorted(TRAJECTORY_DIR.glob("*.npz"))
    if not trajectory_files:
        raise FileNotFoundError(f"No trajectory NPZ files found in {TRAJECTORY_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    bs_array, ut_array = make_arrays()

    manifest = {
        "experiment": "005.3",
        "title": "Mobility-Conditioned CDL Integration",
        "status": "RUNNING",
        "seed": RANDOM_SEED,
        "channel_model": "CDL-A",
        "direction": "downlink",
        "carrier_frequency_hz": CARRIER_FREQUENCY_HZ,
        "num_tx_antennas": NUM_TX_ANTENNAS,
        "num_segments_per_trajectory": NUM_SEGMENTS_PER_TRAJECTORY,
        "channel_sampling_frequency_hz": CHANNEL_SAMPLING_HZ,
        "num_channel_time_steps": NUM_CHANNEL_TIME_STEPS,
        "trajectories": [],
        "segments": [],
        "methodological_limitation": (
            "Each CDL realization uses one representative constant UT velocity. "
            "It is a mobility-conditioned segment realization, not a continuous "
            "channel simulation of the full time-varying trajectory."
        ),
    }

    print("=" * 72)
    print("NEURALBEAM 6G — EXPERIMENT 005.3")
    print("MOBILITY-CONDITIONED CDL INTEGRATION")
    print("=" * 72)
    print("Trajectory files:", len(trajectory_files))
    print("Segments per trajectory:", NUM_SEGMENTS_PER_TRAJECTORY)

    segment_counter = 0

    for trajectory_number, trajectory_path in enumerate(trajectory_files):
        trajectory = load_trajectory(trajectory_path)

        timestamps = trajectory["timestamp_s"].astype(np.float64)
        positions = trajectory["position_xy_m"].astype(np.float64)
        velocity_xy = trajectory["velocity_xy_mps"].astype(np.float64)
        speeds = trajectory["speed_mps"].astype(np.float64)

        if not (
            positions.shape == velocity_xy.shape
            and positions.shape == (timestamps.size, 2)
            and speeds.shape == timestamps.shape
        ):
            raise ValueError(f"Inconsistent trajectory arrays: {trajectory_path.name}")

        if not np.all(np.diff(timestamps) > 0):
            raise ValueError(f"Non-increasing timestamps: {trajectory_path.name}")

        trajectory_id = trajectory_path.stem
        scenario_id = trajectory_id.rsplit("_", 1)[0]
        bounds = segment_bounds(
            timestamps.size,
            NUM_SEGMENTS_PER_TRAJECTORY,
        )

        trajectory_entry = {
            "trajectory_id": trajectory_id,
            "scenario_id": scenario_id,
            "source_file": str(trajectory_path),
            "num_samples": int(timestamps.size),
            "num_segments": len(bounds),
        }
        manifest["trajectories"].append(trajectory_entry)

        for segment_index, (start, end) in enumerate(bounds):
            segment_seed = RANDOM_SEED + segment_counter
            result = generate_segment(
                trajectory_id=trajectory_id,
                scenario_id=scenario_id,
                segment_index=segment_index,
                timestamps=timestamps,
                positions=positions,
                velocity_xy=velocity_xy,
                speeds=speeds,
                start=start,
                end=end,
                bs_array=bs_array,
                ut_array=ut_array,
                seed=segment_seed,
            )

            filename = (
                f"{trajectory_id}_segment_{segment_index:02d}.npz"
            )
            output_path = OUTPUT_DIR / filename

            np.savez_compressed(
                output_path,
                h=result["h"],
                tau=result["tau"],
            )

            segment_metadata = result["metadata"]
            segment_metadata["file"] = str(output_path)
            segment_metadata["h_shape"] = list(result["h"].shape)
            segment_metadata["tau_shape"] = list(result["tau"].shape)
            segment_metadata["channel_finite"] = True
            manifest["segments"].append(segment_metadata)

            print(
                f"{trajectory_id:28s} segment={segment_index} "
                f"speed={segment_metadata['segment_representative_speed_mps']:.2f} "
                f"m/s h={result['h'].shape}"
            )

            segment_counter += 1

    expected_segments = (
        len(trajectory_files) * NUM_SEGMENTS_PER_TRAJECTORY
    )
    if segment_counter != expected_segments:
        raise RuntimeError(
            f"Expected {expected_segments} segments, generated {segment_counter}"
        )

    manifest["status"] = "COMPLETED"
    manifest["summary"] = {
        "trajectory_count": len(trajectory_files),
        "segment_count": segment_counter,
        "channel_realization_count": segment_counter,
        "all_channel_shapes_valid": True,
        "all_channel_values_finite": True,
        "all_delay_values_finite": True,
    }

    manifest_path = OUTPUT_DIR / "cdl_segment_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    print("\nVALIDATION")
    print("-" * 72)
    print("Trajectories processed:", len(trajectory_files))
    print("CDL segments generated:", segment_counter)
    print("Channel tensor dimensions: PASS")
    print("Delay tensor dimensions: PASS")
    print("Finite-value checks: PASS")
    print("Mobility-to-velocity mapping: PASS")
    print("Continuous trajectory channel: NOT CLAIMED")
    print("Manifest:", manifest_path)
    print("005.3 mobility-conditioned CDL generation completed.")


if __name__ == "__main__":
    main()
