"""
NeuralBeam 6G
Experiment 004C.8 — Sionna CDL Spatial Phase Calibration

Corrected implementation.

Important:
CDL path coefficients aggregate rays within clusters.
Cluster mean angles are only approximate references.
This experiment is diagnostic, not a definitive
physical steering-vector validation.
"""

import json
from pathlib import Path

import numpy as np
import torch

from sionna.phy.channel.tr38901 import (
    CDL,
    AntennaArray
)


class CDLSpatialCalibration:

    def __init__(self):

        self.num_antennas = 64
        self.num_beams = 64

        self.carrier_frequency = 3.5e9
        self.delay_spread = 100e-9

        self.speed_of_light = 299792458.0

        self.wavelength = (
            self.speed_of_light / self.carrier_frequency
        )

        self.spacing = 0.5

        self.batch_size = 8
        self.num_time_steps = 200
        self.sampling_frequency = 10e3

        self.results_dir = Path("results")
        self.results_dir.mkdir(exist_ok=True)

        torch.manual_seed(42)
        np.random.seed(42)

        self._initialize_arrays()
        self._initialize_cdl()
        self._generate_channel()

    # ---------------------------------------------------------
    # 1. Antenna arrays
    # ---------------------------------------------------------

    def _initialize_arrays(self):

        self.bs_array = AntennaArray(
            num_rows=1,
            num_cols=self.num_antennas,
            polarization="single",
            polarization_type="V",
            antenna_pattern="38.901",
            carrier_frequency=self.carrier_frequency,
            horizontal_spacing=self.spacing,
            device="cpu"
        )

        self.ut_array = AntennaArray(
            num_rows=1,
            num_cols=1,
            polarization="single",
            polarization_type="V",
            antenna_pattern="38.901",
            carrier_frequency=self.carrier_frequency,
            horizontal_spacing=self.spacing,
            device="cpu"
        )

        positions = self.bs_array.ant_pos

        if isinstance(positions, torch.Tensor):
            positions = positions.detach().cpu().numpy()

        self.positions = np.asarray(positions)

        self.axis = int(
            np.argmax(np.ptp(self.positions, axis=0))
        )

        self.positions_lambda = (
            self.positions / self.wavelength
        )

        self.positions_lambda -= np.mean(
            self.positions_lambda,
            axis=0
        )

        self.axis_positions = (
            self.positions_lambda[:, self.axis]
        )

        print("\nBS ARRAY")
        print("-" * 65)

        print("Number of elements:", len(self.positions))
        print("Array axis:", ["x", "y", "z"][self.axis])
        print("Wavelength:", self.wavelength)
        print("Spacing:", self.spacing, "wavelengths")

    # ---------------------------------------------------------
    # 2. CDL
    # ---------------------------------------------------------

    def _initialize_cdl(self):

        self.cdl = CDL(
            model="A",
            delay_spread=self.delay_spread,
            carrier_frequency=self.carrier_frequency,
            ut_array=self.ut_array,
            bs_array=self.bs_array,
            direction="downlink",
            min_speed=3.0,
            max_speed=30.0,
            device="cpu"
        )

        print("\nCDL CONFIGURATION")
        print("-" * 65)

        print("Model: CDL-A")
        print("Direction: downlink")

    # ---------------------------------------------------------
    # 3. Generate channel
    # ---------------------------------------------------------

    def _generate_channel(self):

        self.h, self.tau = self.cdl(
            batch_size=self.batch_size,
            num_time_steps=self.num_time_steps,
            sampling_frequency=self.sampling_frequency
        )

        self.h_np = self.h.detach().cpu().numpy()

        print("\nCHANNEL")
        print("-" * 65)

        print("Channel shape:", self.h_np.shape)
        print("Delay shape:", tuple(self.tau.shape))

        expected = (
            self.batch_size,
            1,
            1,
            1,
            self.num_antennas,
            23,
            self.num_time_steps
        )

        if self.h_np.shape != expected:
            raise ValueError(
                f"Unexpected channel shape: {self.h_np.shape}"
            )

        print("CHANNEL DIMENSIONS VALIDATED")

    # ---------------------------------------------------------
    # 4. Inspect CDL angles
    # ---------------------------------------------------------

    def _inspect_angles(self):

        print("\nCDL ANGULAR PARAMETERS")
        print("-" * 65)

        self.angles = {}

        for name in ("_aod", "_aoa", "_zod", "_zoa"):

            value = getattr(self.cdl, name, None)

            if value is None:
                raise RuntimeError(
                    f"Missing CDL angular parameter: {name}"
                )

            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()

            value = np.asarray(value)

            self.angles[name] = value

            print(
                name,
                "| shape:", value.shape,
                "| min:", float(np.min(value)),
                "| max:", float(np.max(value))
            )

    # ---------------------------------------------------------
    # 5. Calculate direction cosine
    # ---------------------------------------------------------

    def _calculate_departure_direction_cosine(self):

        aod = self.angles["_aod"]
        zod = self.angles["_zod"]

        direction_components = {
            0: np.sin(zod) * np.cos(aod),
            1: np.sin(zod) * np.sin(aod),
            2: np.cos(zod)
        }

        self.departure_u = direction_components[self.axis]

        print("\nDEPARTURE DIRECTION")
        print("-" * 65)

        print("Direction cosine shape:", self.departure_u.shape)

        print(
            "Direction cosine range:",
            float(np.min(self.departure_u)),
            float(np.max(self.departure_u))
        )

    # ---------------------------------------------------------
    # 6. Extract spatial vectors safely
    # ---------------------------------------------------------

    def _extract_spatial_vector(
        self,
        batch_idx,
        path_idx,
        time_indices
    ):

        # First extract the complete antenna-time matrix.
        #
        # Shape:
        # [64 antennas, 200 time samples]

        matrix = self.h_np[
            batch_idx,
            0,
            0,
            0,
            :,
            path_idx,
            :
        ]

        if matrix.shape != (
            self.num_antennas,
            self.num_time_steps
        ):
            raise ValueError(
                f"Unexpected spatial matrix shape: {matrix.shape}"
            )

        # Then index the time dimension separately.
        # This preserves [antenna, time] ordering.

        spatial_vector = matrix[:, time_indices]

        if spatial_vector.shape != (
            self.num_antennas,
            len(time_indices)
        ):
            raise ValueError(
                f"Unexpected vector shape: {spatial_vector.shape}"
            )

        return spatial_vector

    # ---------------------------------------------------------
    # 7. Spatial calibration
    # ---------------------------------------------------------

    def _evaluate_spatial_vectors(self):

        print("\nSPATIAL CHANNEL CALIBRATION")
        print("-" * 65)

        time_indices = np.linspace(
            0,
            self.num_time_steps - 1,
            20,
            dtype=int
        )

        results = []

        for phase_sign in (-1, 1):

            records = []

            for batch_idx in range(self.batch_size):

                for path_idx in range(self.h_np.shape[5]):

                    spatial_matrix = self._extract_spatial_vector(
                        batch_idx,
                        path_idx,
                        time_indices
                    )

                    # Average complex coefficients over time.
                    vector = np.mean(
                        spatial_matrix,
                        axis=1
                    )

                    vector_norm = np.linalg.norm(vector)

                    if vector_norm < 1e-12:
                        continue

                    vector = vector / vector_norm

                    # Cluster mean direction cosine.
                    ray_u = self.departure_u[path_idx]

                    # Circular averaging is not sufficient for
                    # direction cosines. Calculate the arithmetic
                    # mean of the ray direction cosines.
                    cluster_u = float(np.mean(ray_u))

                    cluster_u = np.clip(
                        cluster_u,
                        -0.95,
                        0.95
                    )

                    steering = np.exp(
                        1j *
                        phase_sign *
                        2.0 *
                        np.pi *
                        cluster_u *
                        self.axis_positions
                    ) / np.sqrt(self.num_antennas)

                    steering /= np.linalg.norm(steering)

                    direct_correlation = abs(
                        np.vdot(steering, vector)
                    )

                    conjugated_correlation = abs(
                        np.vdot(np.conj(steering), vector)
                    )

                    records.append({
                        "batch": batch_idx,
                        "path": path_idx,
                        "direction_cosine": cluster_u,
                        "direct_correlation": float(
                            direct_correlation
                        ),
                        "conjugated_correlation": float(
                            conjugated_correlation
                        )
                    })

            results.append({
                "phase_sign": phase_sign,
                "records": records
            })

        return results

    # ---------------------------------------------------------
    # 8. Summarize
    # ---------------------------------------------------------

    def _summarize(self, results):

        summaries = []

        print("\nCALIBRATION SUMMARY")
        print("=" * 65)

        for result in results:

            entries = result["records"]

            direct = np.array([
                item["direct_correlation"]
                for item in entries
            ])

            conjugated = np.array([
                item["conjugated_correlation"]
                for item in entries
            ])

            summary = {
                "phase_sign": result["phase_sign"],
                "mean_direct_correlation": float(
                    np.mean(direct)
                ),
                "mean_conjugated_correlation": float(
                    np.mean(conjugated)
                ),
                "median_direct_correlation": float(
                    np.median(direct)
                ),
                "median_conjugated_correlation": float(
                    np.median(conjugated)
                ),
                "num_vectors": len(entries)
            }

            summaries.append(summary)

            print("\nPhase sign:", result["phase_sign"])
            print("-" * 65)

            for key, value in summary.items():
                print(f"{key}: {value}")

        return summaries

    # ---------------------------------------------------------
    # 9. Run
    # ---------------------------------------------------------

    def run(self):

        self._inspect_angles()

        self._calculate_departure_direction_cosine()

        records = self._evaluate_spatial_vectors()

        summaries = self._summarize(records)

        output = {
            "experiment": "004C.8",
            "title": "Sionna CDL Spatial Phase Calibration",
            "channel_model": "CDL-A",
            "direction": "downlink",
            "num_antennas": self.num_antennas,
            "carrier_frequency_hz": self.carrier_frequency,
            "spacing_wavelengths": self.spacing,
            "channel_shape": list(self.h_np.shape),
            "summaries": summaries,
            "raw_records": records
        }

        output_path = (
            self.results_dir /
            "cdl_spatial_calibration.json"
        )

        with open(output_path, "w") as file:
            json.dump(output, file, indent=4)

        print("\n")
        print("=" * 65)
        print("EXPERIMENT 004C.8 COMPLETED")
        print("=" * 65)

        print("Saved:", output_path)


if __name__ == "__main__":

    experiment = CDLSpatialCalibration()
    experiment.run()