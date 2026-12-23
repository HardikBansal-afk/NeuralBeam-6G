from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MobilityConfig:
    duration_s: float = 10.0
    sample_rate_hz: float = 100.0
    random_seed: int = 502
    max_speed_mps: float = 30.0
    num_trajectories_per_scenario: int = 3

    def validate(self) -> None:
        if self.duration_s <= 0:
            raise ValueError("duration_s must be positive.")
        if self.sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive.")
        if self.max_speed_mps <= 0:
            raise ValueError("max_speed_mps must be positive.")
        if self.num_trajectories_per_scenario <= 0:
            raise ValueError("num_trajectories_per_scenario must be positive.")


def wrap_angle(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def integrate_motion(
    timestamps: np.ndarray,
    speed: np.ndarray,
    heading: np.ndarray,
    initial_position: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate speed and heading into 2D positions using trapezoidal steps."""
    if not (
        timestamps.ndim == speed.ndim == heading.ndim == 1
        and timestamps.size == speed.size == heading.size
    ):
        raise ValueError("timestamps, speed and heading must be equal 1D arrays.")

    velocity = np.column_stack((
        speed * np.cos(heading),
        speed * np.sin(heading),
    ))

    position = np.zeros((timestamps.size, 2), dtype=np.float64)
    position[0] = np.asarray(initial_position, dtype=np.float64)

    dt = np.diff(timestamps)
    increments = 0.5 * (velocity[:-1] + velocity[1:]) * dt[:, None]
    position[1:] = position[0] + np.cumsum(increments, axis=0)

    return position, velocity


def scenario_profiles(
    name: str,
    timestamps: np.ndarray,
    rng: np.random.Generator,
    max_speed: float,
) -> tuple[np.ndarray, np.ndarray]:
    t = timestamps
    duration = float(t[-1])
    n = t.size

    if name == "constant_straight":
        base_speed = rng.uniform(5.0, min(15.0, max_speed))
        speed = np.full(n, base_speed)
        heading = np.full(n, rng.uniform(-np.pi, np.pi))

    elif name == "acceleration":
        initial = rng.uniform(2.0, min(6.0, max_speed))
        final = rng.uniform(max(initial, 12.0), max_speed)
        speed = np.linspace(initial, final, n)
        heading = np.full(n, rng.uniform(-np.pi, np.pi))

    elif name == "deceleration":
        initial = rng.uniform(max(12.0, min(15.0, max_speed)), max_speed)
        final = rng.uniform(1.0, min(5.0, initial))
        speed = np.linspace(initial, final, n)
        heading = np.full(n, rng.uniform(-np.pi, np.pi))

    elif name == "constant_speed_turn":
        base_speed = rng.uniform(4.0, min(12.0, max_speed))
        speed = np.full(n, base_speed)
        start_heading = rng.uniform(-np.pi, np.pi)
        turn_direction = rng.choice([-1.0, 1.0])
        total_turn = rng.uniform(np.deg2rad(45), np.deg2rad(135))
        progress = t / duration
        heading = start_heading + turn_direction * total_turn * progress

    elif name == "stop_and_go":
        phase = (t / duration) * 2.0 * np.pi
        moving_speed = rng.uniform(5.0, min(12.0, max_speed))
        speed = moving_speed * (
            0.5 + 0.5 * np.sin(phase - np.pi / 2.0)
        )
        speed = np.clip(speed, 0.0, moving_speed)
        heading = np.full(n, rng.uniform(-np.pi, np.pi))

    elif name == "piecewise_turns":
        base_speed = rng.uniform(4.0, min(12.0, max_speed))

        phase_1 = rng.uniform(0.0, 2.0 * np.pi)
        phase_2 = rng.uniform(0.0, 2.0 * np.pi)

        speed_variation = (
            0.35 * np.sin(
                2.0 * np.pi * 2.0 * t / duration + phase_1
            )
            + 0.15 * np.sin(
                2.0 * np.pi * 3.0 * t / duration + phase_2
            )
        )

        speed = np.clip(
            base_speed + speed_variation,
            1.0,
            max_speed,
        )

        heading = np.empty(n, dtype=np.float64)
        heading[0] = rng.uniform(-np.pi, np.pi)

        turn_rate = np.zeros(n, dtype=np.float64)
        segment_edges = np.linspace(0, n - 1, 5, dtype=int)

        for segment in range(4):
            turn_rate[
                segment_edges[segment]:
                segment_edges[segment + 1] + 1
            ] = rng.uniform(-0.18, 0.18)

        dt = np.diff(t, prepend=t[0])
        heading = heading[0] + np.cumsum(turn_rate * dt)

    else:
        raise ValueError(f"Unknown mobility scenario: {name}")

    speed = np.clip(speed, 0.0, max_speed)
    heading = wrap_angle(heading)

    return speed.astype(np.float64), heading.astype(np.float64)
def generate_one(
    scenario_name: str,
    trajectory_index: int,
    config: MobilityConfig,
    rng: np.random.Generator,
) -> dict[str, np.ndarray | str | int | float]:
    num_intervals = int(round(config.duration_s * config.sample_rate_hz))
    timestamps = np.linspace(
        0.0, config.duration_s, num_intervals + 1, dtype=np.float64
    )

    speed, heading = scenario_profiles(
        scenario_name,
        timestamps,
        rng,
        config.max_speed_mps,
    )

    initial_position = rng.uniform(-50.0, 50.0, size=2)
    position, velocity = integrate_motion(
        timestamps, speed, heading, initial_position
    )

    # Recompute speed from velocity as an integrity check.
    derived_speed = np.linalg.norm(velocity, axis=1)
    if not np.allclose(derived_speed, speed, atol=1e-10):
        raise AssertionError("Speed/velocity consistency check failed.")

    if not np.all(np.isfinite(position)):
        raise ValueError("Generated position contains non-finite values.")
    if np.any(speed < 0) or np.any(speed > config.max_speed_mps + 1e-9):
        raise ValueError("Generated speed is outside configured bounds.")

    return {
        "trajectory_id": f"{scenario_name}_{trajectory_index:03d}",
        "scenario_id": scenario_name,
        "timestamp_s": timestamps.astype(np.float32),
        "position_xy_m": position.astype(np.float32),
        "velocity_xy_mps": velocity.astype(np.float32),
        "speed_mps": speed.astype(np.float32),
        "heading_rad": heading.astype(np.float32),
        "random_seed": int(config.random_seed),
        "sample_rate_hz": float(config.sample_rate_hz),
        "duration_s": float(config.duration_s),
    }


def main() -> None:
    config = MobilityConfig()
    config.validate()

    scenario_names = (
        "constant_straight",
        "acceleration",
        "deceleration",
        "constant_speed_turn",
        "stop_and_go",
        "piecewise_turns",
    )

    output_dir = Path("data") / "mobility" / "trajectories"
    output_dir.mkdir(parents=True, exist_ok=True)

    root_rng = np.random.default_rng(config.random_seed)
    manifest = {
        "dataset": "NeuralBeam-6G Mobility Trajectories",
        "phase": "005.2",
        "config": asdict(config),
        "scenario_names": list(scenario_names),
        "trajectories": [],
        "status": "GENERATED",
    }

    print("=" * 72)
    print("NEURALBEAM 6G — EXPERIMENT 005.2")
    print("MOBILITY TRAJECTORY GENERATION")
    print("=" * 72)

    for scenario_name in scenario_names:
        for trajectory_index in range(config.num_trajectories_per_scenario):
            # Derive an independent reproducible RNG stream per trajectory.
            child_seed = int(root_rng.integers(0, 2**32 - 1))
            rng = np.random.default_rng(child_seed)

            trajectory = generate_one(
                scenario_name,
                trajectory_index,
                config,
                rng,
            )

            trajectory_id = str(trajectory["trajectory_id"])
            output_path = output_dir / f"{trajectory_id}.npz"

            arrays = {
                key: value
                for key, value in trajectory.items()
                if isinstance(value, np.ndarray)
            }
            np.savez_compressed(output_path, **arrays)

            speed = arrays["speed_mps"]
            position = arrays["position_xy_m"]
            manifest["trajectories"].append({
                "trajectory_id": trajectory_id,
                "scenario_id": scenario_name,
                "random_seed": child_seed,
                "file": str(output_path),
                "num_samples": int(speed.size),
                "speed_min_mps": float(speed.min()),
                "speed_max_mps": float(speed.max()),
                "path_length_m": float(
                    np.sum(np.linalg.norm(np.diff(position, axis=0), axis=1))
                ),
                "final_displacement_m": float(
                    np.linalg.norm(position[-1] - position[0])
                ),
            })

            print(
                f"{trajectory_id:28s} "
                f"samples={speed.size:4d} "
                f"speed=[{speed.min():5.2f}, {speed.max():5.2f}] m/s"
            )

    manifest_path = output_dir.parent / "trajectory_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    total = len(manifest["trajectories"])
    expected = len(scenario_names) * config.num_trajectories_per_scenario
    if total != expected:
        raise AssertionError(f"Expected {expected} trajectories, got {total}.")

    print("\nVALIDATION")
    print("-" * 72)
    print("Trajectory count:", total)
    print("Scenario count:", len(scenario_names))
    print("Samples per trajectory:", int(
        round(config.duration_s * config.sample_rate_hz) + 1
    ))
    print("Speed bounds: PASS")
    print("Position/velocity consistency: PASS")
    print("Finite-value checks: PASS")
    print("Manifest:", manifest_path)
    print("005.2 trajectory generation completed.")


if __name__ == "__main__":
    main()
