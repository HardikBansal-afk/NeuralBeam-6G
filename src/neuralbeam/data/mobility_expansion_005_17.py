from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from neuralbeam.data.mobility_generator import (
    MobilityConfig,
    generate_one,
)


SCENARIO_NAMES = (
    "constant_straight",
    "acceleration",
    "deceleration",
    "constant_speed_turn",
    "stop_and_go",
    "piecewise_turns",
)


def validate_trajectory(
    trajectory: dict,
    config: MobilityConfig,
) -> dict:

    timestamps = trajectory["timestamp_s"]
    position = trajectory["position_xy_m"]
    velocity = trajectory["velocity_xy_mps"]
    speed = trajectory["speed_mps"]
    heading = trajectory["heading_rad"]

    if timestamps.ndim != 1:
        raise ValueError("Invalid timestamp dimensions.")

    if position.shape != (timestamps.size, 2):
        raise ValueError("Invalid position dimensions.")

    if velocity.shape != (timestamps.size, 2):
        raise ValueError("Invalid velocity dimensions.")

    if speed.shape != timestamps.shape:
        raise ValueError("Invalid speed dimensions.")

    if heading.shape != timestamps.shape:
        raise ValueError("Invalid heading dimensions.")

    arrays = (
        timestamps,
        position,
        velocity,
        speed,
        heading,
    )

    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError("Non-finite trajectory values detected.")

    if not np.all(np.diff(timestamps) > 0):
        raise ValueError("Timestamps must be strictly increasing.")

    derived_speed = np.linalg.norm(
        velocity,
        axis=1,
    )

    if not np.allclose(
        derived_speed,
        speed,
        atol=1e-5,
    ):
        raise ValueError("Speed/velocity consistency failed.")

    if np.any(speed < 0):
        raise ValueError("Negative speed detected.")

    if np.any(speed > config.max_speed_mps + 1e-5):
        raise ValueError("Maximum speed exceeded.")

    dt = np.diff(timestamps)

    expected_increments = (
        0.5
        * (velocity[:-1] + velocity[1:])
        * dt[:, None]
    )

    actual_increments = np.diff(
        position,
        axis=0,
    )

    if not np.allclose(
        actual_increments,
        expected_increments,
        atol=2e-4,
        rtol=1e-5,
    ):
        max_error = float(
            np.max(
                np.abs(
                    actual_increments - expected_increments
                )
            )
        )

        raise ValueError(
            "Position integration consistency failed. "
            f"Maximum per-step error: {max_error:.8e}"
        )

    acceleration = np.diff(
        velocity,
        axis=0,
    ) / dt[:, None]

    acceleration_magnitude = np.linalg.norm(
        acceleration,
        axis=1,
    )

    if np.any(acceleration_magnitude > 5.0):
        raise ValueError(
            "Maximum acceleration exceeds 5 m/s². "
            f"Observed: {acceleration_magnitude.max():.4f}"
        )

    return {
        "speed_min_mps": float(speed.min()),
        "speed_max_mps": float(speed.max()),
        "mean_speed_mps": float(speed.mean()),
        "max_acceleration_mps2": float(
            acceleration_magnitude.max()
        ),
        "path_length_m": float(
            np.sum(
                np.linalg.norm(
                    np.diff(position, axis=0),
                    axis=1,
                )
            )
        ),
        "final_displacement_m": float(
            np.linalg.norm(position[-1] - position[0])
        ),
    }



def main() -> None:

    config = MobilityConfig(
        duration_s=10.0,
        sample_rate_hz=100.0,
        random_seed=517,
        max_speed_mps=30.0,
        num_trajectories_per_scenario=20,
    )

    config.validate()

    output_dir = (
        Path("data")
        / "mobility"
        / "expanded_trajectories_005_17"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    root_rng = np.random.default_rng(
        config.random_seed
    )

    expected_samples = (
        int(round(
            config.duration_s * config.sample_rate_hz
        ))
        + 1
    )

    expected_total = (
        len(SCENARIO_NAMES)
        * config.num_trajectories_per_scenario
    )

    manifest = {
        "dataset": "NeuralBeam-6G Expanded Mobility Dataset",
        "experiment": "005.17",
        "status": "GENERATING",
        "config": asdict(config),
        "scenario_names": list(SCENARIO_NAMES),
        "total_expected_trajectories": expected_total,
        "samples_per_trajectory": expected_samples,
        "trajectories": [],
    }

    print("=" * 72)
    print("NEURALBEAM 6G — EXPERIMENT 005.17")
    print("EXPANDED MOBILITY DATASET GENERATION")
    print("=" * 72)

    print("Scenarios:", len(SCENARIO_NAMES))
    print(
        "Trajectories per scenario:",
        config.num_trajectories_per_scenario,
    )
    print("Expected total:", expected_total)
    print("Samples per trajectory:", expected_samples)
    print("Root seed:", config.random_seed)

    trajectory_ids = set()

    for scenario_name in SCENARIO_NAMES:

        print("\n" + "-" * 72)
        print("SCENARIO:", scenario_name)
        print("-" * 72)

        for trajectory_index in range(
            config.num_trajectories_per_scenario
        ):

            child_seed = int(
                root_rng.integers(
                    0,
                    2**32 - 1,
                )
            )

            rng = np.random.default_rng(child_seed)

            trajectory = generate_one(
                scenario_name,
                trajectory_index,
                config,
                rng,
            )

            trajectory["random_seed"] = child_seed

            trajectory_id = str(
                trajectory["trajectory_id"]
            )

            if trajectory_id in trajectory_ids:
                raise ValueError(
                    f"Duplicate trajectory ID: {trajectory_id}"
                )

            trajectory_ids.add(trajectory_id)

            statistics = validate_trajectory(
                trajectory,
                config,
            )

            arrays = {
                key: value
                for key, value in trajectory.items()
                if isinstance(value, np.ndarray)
            }

            output_path = (
                output_dir
                / f"{trajectory_id}.npz"
            )

            if output_path.exists():
                raise FileExistsError(
                    f"Refusing to overwrite {output_path}"
                )

            np.savez_compressed(
                output_path,
                **arrays,
            )

            manifest["trajectories"].append({
                "trajectory_id": trajectory_id,
                "scenario_id": scenario_name,
                "random_seed": child_seed,
                "file": str(output_path),
                "num_samples": int(
                    arrays["timestamp_s"].size
                ),
                **statistics,
            })

            print(
                f"{trajectory_id:28s} "
                f"speed=[{statistics['speed_min_mps']:6.2f}, "
                f"{statistics['speed_max_mps']:6.2f}] "
                f"mean={statistics['mean_speed_mps']:6.2f} "
                f"accel={statistics['max_acceleration_mps2']:6.2f}"
            )

    total = len(manifest["trajectories"])

    scenario_counts = {
        scenario: sum(
            item["scenario_id"] == scenario
            for item in manifest["trajectories"]
        )
        for scenario in SCENARIO_NAMES
    }

    all_sample_counts_valid = all(
        item["num_samples"] == expected_samples
        for item in manifest["trajectories"]
    )

    all_seeds_unique = (
        len({
            item["random_seed"]
            for item in manifest["trajectories"]
        })
        == total
    )

    all_scenarios_balanced = all(
        count == config.num_trajectories_per_scenario
        for count in scenario_counts.values()
    )

    validation = {
        "expected_trajectories": expected_total,
        "actual_trajectories": total,
        "unique_trajectory_ids": len(trajectory_ids),
        "unique_random_seeds": len({
            item["random_seed"]
            for item in manifest["trajectories"]
        }),
        "scenario_counts": scenario_counts,
        "all_sample_counts_valid": all_sample_counts_valid,
        "all_seeds_unique": all_seeds_unique,
        "all_scenarios_balanced": all_scenarios_balanced,
        "trajectory_integrity_checks": "PASS",
    }

    validation["passed"] = all([
        total == expected_total,
        len(trajectory_ids) == expected_total,
        all_sample_counts_valid,
        all_seeds_unique,
        all_scenarios_balanced,
    ])

    manifest["validation"] = validation

    manifest["status"] = (
        "GENERATED"
        if validation["passed"]
        else "FAILED"
    )

    manifest_path = (
        output_dir
        / "expanded_trajectory_manifest.json"
    )

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("FINAL VALIDATION")
    print("=" * 72)

    print(
        json.dumps(
            validation,
            indent=2,
        )
    )

    print("\nManifest:", manifest_path)

    if not validation["passed"]:
        raise RuntimeError(
            "005.17 validation failed."
        )

    print("\n005.17 mobility expansion completed.")


if __name__ == "__main__":
    main()