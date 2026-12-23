from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import torch
from sionna.phy.channel.tr38901 import AntennaArray


PROJECT_ROOT = Path.cwd()

INPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "mobility"
    / "expanded_cdl_segments_005_18"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "mobility"
    / "expanded_beam_features_005_19"
    / "beam_features"
)

MANIFEST_PATH = INPUT_DIR / "expanded_cdl_segment_manifest.json"

CARRIER_FREQUENCY_HZ = 3.5e9
SUBCARRIER_SPACING_HZ = 15e3
NUM_ACTIVE_SUBCARRIERS = 200
NUM_TX_ANTENNAS = 64
NUM_BEAMS = 64

SPEED_OF_LIGHT = 299792458.0
EPSILON = 1e-12


def load_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Missing expanded CDL manifest: {MANIFEST_PATH}"
        )

    with MANIFEST_PATH.open(encoding="utf-8") as file:
        manifest = json.load(file)

    if manifest.get("status") != "COMPLETED":
        raise ValueError("Expanded CDL manifest is not COMPLETED.")

    segments = manifest.get("segments")

    if not isinstance(segments, list) or not segments:
        raise ValueError("Manifest contains no CDL segments.")

    return manifest


def make_codebooks() -> tuple[np.ndarray, np.ndarray]:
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

    positions = bs_array.ant_pos

    if isinstance(positions, torch.Tensor):
        positions = positions.detach().cpu().numpy()

    positions = np.asarray(positions, dtype=np.float64)

    wavelength = SPEED_OF_LIGHT / CARRIER_FREQUENCY_HZ

    spans = np.ptp(positions, axis=0)
    axis = int(np.argmax(spans))

    positions_lambda = positions / wavelength
    positions_lambda -= np.mean(positions_lambda, axis=0)

    axis_positions = positions_lambda[:, axis]

    spacing = np.diff(np.sort(axis_positions))

    if not np.allclose(spacing, 0.5, atol=1e-5):
        raise RuntimeError(
            "Transmit array spacing is not 0.5 wavelength."
        )

    direction_cosines = np.linspace(-0.95, 0.95, NUM_BEAMS)

    direct = np.exp(
        -2j
        * np.pi
        * direction_cosines[:, None]
        * axis_positions[None, :]
    ) / np.sqrt(NUM_TX_ANTENNAS)

    conjugated = np.conj(direct)

    if not np.allclose(
        np.linalg.norm(direct, axis=1),
        1.0,
        atol=1e-10,
    ):
        raise RuntimeError("Beam codebook unit-norm validation failed.")

    return (
        direct.astype(np.complex128),
        conjugated.astype(np.complex128),
    )


def make_frequency_grid() -> np.ndarray:
    half = NUM_ACTIVE_SUBCARRIERS // 2

    indices = np.concatenate(
        (
            np.arange(-half, 0),
            np.arange(1, half + 1),
        )
    )

    frequencies = indices.astype(np.float64) * SUBCARRIER_SPACING_HZ

    if frequencies.size != NUM_ACTIVE_SUBCARRIERS:
        raise RuntimeError("Incorrect active-subcarrier count.")

    if np.any(frequencies == 0):
        raise RuntimeError("DC must be excluded.")

    return frequencies


def calculate_frequency_response(
    h: np.ndarray,
    tau: np.ndarray,
    frequencies: np.ndarray,
) -> np.ndarray:

    if h.ndim != 7:
        raise ValueError(f"Expected 7D h tensor, got {h.shape}")

    if tau.ndim != 4:
        raise ValueError(f"Expected 4D tau tensor, got {tau.shape}")

    channel = h[0, 0, 0, 0, :, :, :]
    delays = tau[0, 0, 0, :]

    if channel.shape[0] != NUM_TX_ANTENNAS:
        raise ValueError("Unexpected transmit antenna dimension.")

    if channel.shape[1] != delays.size:
        raise ValueError("Path count differs between h and tau.")

    phase = np.exp(
        -2j
        * np.pi
        * delays[None, :, None]
        * frequencies[:, None, None]
    )

    response = np.sum(
        channel[:, None, :, :] * phase[None, :, :, :],
        axis=2,
    )

    expected = (
        NUM_TX_ANTENNAS,
        NUM_ACTIVE_SUBCARRIERS,
        h.shape[-1],
    )

    if response.shape != expected:
        raise RuntimeError(
            f"Frequency response shape {response.shape}; "
            f"expected {expected}"
        )

    if (
        not np.isfinite(response.real).all()
        or not np.isfinite(response.imag).all()
    ):
        raise RuntimeError(
            "Frequency response contains non-finite values."
        )

    return response


def calculate_beam_power(
    response: np.ndarray,
    codebook: np.ndarray,
) -> np.ndarray:

    received = np.einsum(
        "akt,ba->bkt",
        response,
        codebook,
        optimize=True,
    )

    power_bkt = np.abs(received) ** 2

    return np.transpose(
        power_bkt,
        (2, 1, 0),
    ).astype(np.float32)


def process_segment(
    segment_metadata: dict,
    direct_codebook: np.ndarray,
    conjugated_codebook: np.ndarray,
    frequencies: np.ndarray,
) -> dict:

    segment_path = Path(segment_metadata["file"])

    if not segment_path.is_absolute():
        segment_path = PROJECT_ROOT / segment_path

    if not segment_path.exists():
        raise FileNotFoundError(
            f"Missing CDL segment: {segment_path}"
        )

    with np.load(segment_path) as data:
        h = data["h"]
        tau = data["tau"]

    response = calculate_frequency_response(
        h,
        tau,
        frequencies,
    )

    direct_power = calculate_beam_power(
        response,
        direct_codebook,
    )

    conjugated_power = calculate_beam_power(
        response,
        conjugated_codebook,
    )

    expected_shape = (
        response.shape[-1],
        NUM_ACTIVE_SUBCARRIERS,
        NUM_BEAMS,
    )

    if direct_power.shape != expected_shape:
        raise RuntimeError(
            f"Beam-power shape {direct_power.shape}; "
            f"expected {expected_shape}"
        )

    direct_max = np.max(direct_power, axis=-1)
    conjugated_max = np.max(conjugated_power, axis=-1)

    max_power_error = float(
        np.max(np.abs(direct_max - conjugated_max))
    )

    if not np.allclose(
        direct_max,
        conjugated_max,
        rtol=1e-5,
        atol=1e-6,
    ):
        raise RuntimeError(
            "Direct/conjugated maximum beam powers disagree."
        )

    direct_db = 10.0 * np.log10(
        np.maximum(direct_power, EPSILON)
    )

    conjugated_db = 10.0 * np.log10(
        np.maximum(conjugated_power, EPSILON)
    )

    optimal_index = np.argmax(
        direct_power,
        axis=-1,
    ).astype(np.int16)

    optimal_power = np.max(
        direct_power,
        axis=-1,
    ).astype(np.float32)

    output_name = (
        segment_path.stem
        + "_beam_features.npz"
    )

    output_path = OUTPUT_DIR / output_name

    np.savez_compressed(
        output_path,
        channel_frequency_response=response.astype(np.complex64),
        beam_power=direct_power,
        beam_power_db=direct_db.astype(np.float32),
        optimal_beam_index=optimal_index,
        optimal_beam_power=optimal_power,
        beam_power_conjugated=conjugated_power,
        beam_power_conjugated_db=conjugated_db.astype(np.float32),
        frequencies_hz=frequencies.astype(np.float32),
    )

    return {
        "trajectory_id": segment_metadata["trajectory_id"],
        "scenario_id": segment_metadata["scenario_id"],
        "segment_index": segment_metadata["segment_index"],
        "random_seed": segment_metadata.get("random_seed"),
        "source_cdl_file": str(segment_path),
        "feature_file": str(output_path),
        "num_time_samples": int(response.shape[-1]),
        "channel_frequency_response_shape": list(response.shape),
        "beam_power_shape": list(direct_power.shape),
        "optimal_beam_index_shape": list(optimal_index.shape),
        "unique_optimal_beams": int(
            np.unique(optimal_index).size
        ),
        "mean_oracle_beam_power": float(
            np.mean(optimal_power)
        ),
        "mean_beam_power": float(
            np.mean(direct_power)
        ),
        "max_direct_conjugated_oracle_power_error": (
            max_power_error
        ),
        "finite_values": True,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = load_manifest()
    segments = manifest["segments"]

    direct_codebook, conjugated_codebook = make_codebooks()
    frequencies = make_frequency_grid()

    expected_count = 360

    if len(segments) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} CDL segments, "
            f"found {len(segments)}."
        )

    trajectory_ids = {
        item["trajectory_id"]
        for item in segments
    }

    if len(trajectory_ids) != 120:
        raise RuntimeError(
            f"Expected 120 trajectories, found {len(trajectory_ids)}."
        )

    segment_keys = {
        (
            item["trajectory_id"],
            item["segment_index"],
        )
        for item in segments
    }

    if len(segment_keys) != expected_count:
        raise RuntimeError(
            "Duplicate trajectory/segment entries detected."
        )

    estimated_raw_gb = (
        expected_count
        * NUM_TX_ANTENNAS
        * NUM_ACTIVE_SUBCARRIERS
        * 200
        * 4
        * 5
        / 1e9
    )

    disk_usage = shutil.disk_usage(PROJECT_ROOT)

    print("=" * 72)
    print("NEURALBEAM 6G — EXPERIMENT 005.19")
    print("EXPANDED OFDM BEAM FEATURE EXTRACTION")
    print("=" * 72)

    print("Expanded trajectories:", len(trajectory_ids))
    print("CDL segments:", len(segments))
    print("Antennas:", NUM_TX_ANTENNAS)
    print("Active subcarriers:", NUM_ACTIVE_SUBCARRIERS)
    print("Candidate beams:", NUM_BEAMS)
    print(
        f"Estimated uncompressed feature storage: "
        f"{estimated_raw_gb:.2f} GB"
    )
    print(
        f"Available disk space: "
        f"{disk_usage.free / 1e9:.2f} GB"
    )

    if disk_usage.free < estimated_raw_gb * 1e9:
        print(
            "WARNING: Available disk space is below the "
            "estimated uncompressed feature size."
        )

    results = []

    for index, segment in enumerate(segments, start=1):
        result = process_segment(
            segment,
            direct_codebook,
            conjugated_codebook,
            frequencies,
        )

        results.append(result)

        print(
            f"[{index:03d}/{len(segments):03d}] "
            f"{result['trajectory_id']} "
            f"segment={result['segment_index']} "
            f"scenario={result['scenario_id']} "
            f"unique_beams={result['unique_optimal_beams']} "
            f"symmetry_error="
            f"{result['max_direct_conjugated_oracle_power_error']:.3e}"
        )

    if len(results) != expected_count:
        raise RuntimeError(
            f"Processed {len(results)} of {expected_count} segments."
        )

    all_finite = all(
        item["finite_values"]
        for item in results
    )

    max_symmetry_error = max(
        item["max_direct_conjugated_oracle_power_error"]
        for item in results
    )

    if not all_finite:
        raise RuntimeError(
            "One or more feature files failed finite checks."
        )

    summary = {
        "experiment": "005.19",
        "title": "Expanded OFDM Channel and Beam-Power Extraction",
        "status": "COMPLETED",
        "source_experiment": "005.18",
        "num_trajectories": len(trajectory_ids),
        "num_segments_processed": len(results),
        "num_antennas": NUM_TX_ANTENNAS,
        "num_active_subcarriers": NUM_ACTIVE_SUBCARRIERS,
        "num_candidate_beams": NUM_BEAMS,
        "subcarrier_spacing_hz": SUBCARRIER_SPACING_HZ,
        "frequency_grid_dc_excluded": True,
        "primary_beam_power_convention": (
            "direct codebook, provisional"
        ),
        "phase_convention_note": (
            "The physical Sionna spatial phase convention remains "
            "unresolved. Conjugated-codebook beam power is also "
            "stored for audit; both codebooks have matching "
            "per-sample maximum power."
        ),
        "array_shapes": {
            "channel_frequency_response": [
                "tx_antenna",
                "subcarrier",
                "time",
            ],
            "beam_power": [
                "time",
                "subcarrier",
                "beam",
            ],
            "optimal_beam_index": [
                "time",
                "subcarrier",
            ],
        },
        "segments": results,
    }

    summary_path = (
        OUTPUT_DIR
        / "expanded_beam_feature_manifest.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
        )

    print("\nVALIDATION")
    print("-" * 72)
    print("Trajectories processed:", len(trajectory_ids))
    print("Segments processed:", len(results))
    print("Frequency response shape: [64, 200, 200]")
    print("Beam power shape: [200, 200, 64]")
    print("Optimal beam labels shape: [200, 200]")
    print("Finite-value checks: PASS")
    print("Direct/conjugated oracle power equivalence: PASS")
    print("Maximum oracle-power difference:", max_symmetry_error)
    print("Physical phase convention: NOT DETERMINED")
    print("Manifest:", summary_path)
    print("005.19 completed.")


if __name__ == "__main__":
    main()