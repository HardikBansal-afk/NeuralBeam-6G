"""
NeuralBeam 6G
Experiment 004C.7 — Physical Angle-to-Beam Validation

Validates:
1. Actual Sionna ULA geometry.
2. Physical antenna spacing in wavelengths.
3. Synthetic plane-wave direction mapping.
4. Direct and conjugated beamforming conventions.
5. Angular estimation error.

This experiment validates synthetic geometric mapping.
It does not independently prove Sionna CDL's internal
spatial phase convention.
"""

import json
from pathlib import Path

import numpy as np

from sionna.phy.channel.tr38901 import AntennaArray


class PhysicalAngleValidator:

    def __init__(self):

        self.num_antennas = 64
        self.num_beams = 64

        self.spacing = 0.5
        self.carrier_frequency = 3.5e9
        self.speed_of_light = 299792458.0

        self.wavelength = (
            self.speed_of_light / self.carrier_frequency
        )

        self.u_grid = np.linspace(
            -0.95,
            0.95,
            self.num_beams
        )

        self.results_dir = Path("results")
        self.results_dir.mkdir(exist_ok=True)

        self._initialize_array()
        self._initialize_codebook()

    # ---------------------------------------------------------
    # 1. Initialize Sionna array
    # ---------------------------------------------------------

    def _initialize_array(self):

        self.array = AntennaArray(
            num_rows=1,
            num_cols=self.num_antennas,
            polarization="single",
            polarization_type="V",
            antenna_pattern="38.901",
            carrier_frequency=self.carrier_frequency,
            horizontal_spacing=self.spacing,
            device="cpu"
        )

        positions = self.array.ant_pos

        if hasattr(positions, "detach"):
            positions = positions.detach().cpu().numpy()

        self.positions = np.asarray(positions)

        print("\nSIONNA ARRAY GEOMETRY")
        print("-" * 65)

        print("Position shape:", self.positions.shape)
        print("First three positions:")
        print(self.positions[:3])

        print("Last three positions:")
        print(self.positions[-3:])

        self._validate_geometry()

    def _validate_geometry(self):

        if self.positions.shape != (self.num_antennas, 3):
            raise ValueError(
                f"Unexpected array shape: {self.positions.shape}"
            )

        coordinate_ranges = np.ptp(
            self.positions,
            axis=0
        )

        self.array_axis = int(
            np.argmax(coordinate_ranges)
        )

        axis_names = ["x", "y", "z"]

        print("\nDetected array axis:", axis_names[self.array_axis])

        sorted_positions = np.sort(
            self.positions[:, self.array_axis]
        )

        spacing_m = np.diff(sorted_positions)

        measured_spacing_m = float(
            np.mean(spacing_m)
        )

        measured_spacing_lambda = (
            measured_spacing_m / self.wavelength
        )

        spacing_std_lambda = float(
            np.std(spacing_m) / self.wavelength
        )

        print(
            "Measured spacing (metres):",
            measured_spacing_m
        )

        print(
            "Measured spacing (wavelengths):",
            measured_spacing_lambda
        )

        print(
            "Spacing standard deviation (wavelengths):",
            spacing_std_lambda
        )

        if not np.isclose(
            measured_spacing_lambda,
            self.spacing,
            atol=1e-4
        ):
            raise ValueError(
                "Antenna spacing does not match "
                "the expected wavelength spacing."
            )

        if spacing_std_lambda > 1e-4:
            raise ValueError(
                "Antenna spacing is not uniform."
            )

        self.normalized_positions = (
            self.positions -
            np.mean(self.positions, axis=0)
        )

        print("ARRAY GEOMETRY VALIDATED")

    # ---------------------------------------------------------
    # 2. Initialize codebook
    # ---------------------------------------------------------

    def _initialize_codebook(self):

        self.element_positions_lambda = (
            self.normalized_positions / self.wavelength
        )

        self.axis_positions = (
            self.element_positions_lambda[:, self.array_axis]
        )

        self.beam_angles_deg = np.rad2deg(
            np.arcsin(self.u_grid)
        )

        self.codebook = np.exp(
            -2j * np.pi *
            self.u_grid[:, None] *
            self.axis_positions[None, :]
        ) / np.sqrt(self.num_antennas)

        norms = np.linalg.norm(
            self.codebook,
            axis=1
        )

        print("\nCODEBOOK VALIDATION")
        print("-" * 65)

        print("Codebook shape:", self.codebook.shape)
        print("Minimum norm:", norms.min())
        print("Maximum norm:", norms.max())

        if not np.allclose(norms, 1.0, atol=1e-6):
            raise ValueError("Codebook normalization failed.")

        print("CODEBOOK VALIDATED")

    # ---------------------------------------------------------
    # 3. Generate synthetic plane wave
    # ---------------------------------------------------------

    def generate_plane_wave(
        self,
        azimuth_deg,
        phase_sign
    ):

        azimuth_rad = np.deg2rad(azimuth_deg)

        direction_cosine = np.sin(azimuth_rad)

        phase = (
            phase_sign *
            2.0 *
            np.pi *
            direction_cosine *
            self.axis_positions
        )

        response = np.exp(1j * phase)

        return response / np.sqrt(self.num_antennas)

    # ---------------------------------------------------------
    # 4. Evaluate codebook convention
    # ---------------------------------------------------------

    def evaluate_convention(
        self,
        phase_sign,
        convention_name
    ):

        print("\n")
        print("=" * 75)

        print(
            f"PHASE SIGN: {phase_sign:+d} | "
            f"CONVENTION: {convention_name.upper()}"
        )

        print("=" * 75)

        test_angles = np.linspace(
            -70,
            70,
            29
        )

        if convention_name == "conjugated":
            beam_weights = np.conj(self.codebook)
        else:
            beam_weights = self.codebook

        records = []

        for angle in test_angles:

            channel = self.generate_plane_wave(
                azimuth_deg=angle,
                phase_sign=phase_sign
            )

            responses = beam_weights @ channel

            powers = np.abs(responses) ** 2

            selected_index = int(
                np.argmax(powers)
            )

            selected_u = self.u_grid[selected_index]

            selected_angle = np.rad2deg(
                np.arcsin(selected_u)
            )

            angular_error = abs(
                selected_angle - angle
            )

            records.append({
                "incident_angle_deg": float(angle),
                "selected_beam": selected_index,
                "selected_angle_deg": float(selected_angle),
                "angular_error_deg": float(angular_error),
                "maximum_beam_power": float(
                    powers[selected_index]
                )
            })

        errors = np.array([
            item["angular_error_deg"]
            for item in records
        ])

        mean_error = float(np.mean(errors))
        max_error = float(np.max(errors))

        unique_beams = len({
            item["selected_beam"]
            for item in records
        })

        print("\nSUMMARY")
        print("-" * 65)

        print("Number of test angles:", len(test_angles))
        print("Unique selected beams:", unique_beams)
        print("Mean angular error:", mean_error, "degrees")
        print("Maximum angular error:", max_error, "degrees")

        print("\nANGLE MAPPING")
        print("-" * 65)

        print(
            f"{'Incident':>12} "
            f"{'Beam':>8} "
            f"{'Selected':>14} "
            f"{'Error':>12}"
        )

        for item in records:

            print(
                f"{item['incident_angle_deg']:>12.2f} "
                f"{item['selected_beam']:>8} "
                f"{item['selected_angle_deg']:>14.2f} "
                f"{item['angular_error_deg']:>12.4f}"
            )

        return {
            "convention": convention_name,
            "phase_sign": phase_sign,
            "mean_angular_error_deg": mean_error,
            "maximum_angular_error_deg": max_error,
            "unique_beams": unique_beams,
            "records": records
        }

    # ---------------------------------------------------------
    # 5. Run experiment
    # ---------------------------------------------------------

    def run(self):

        print("\n")
        print("=" * 75)
        print("NEURALBEAM 6G — PHYSICAL ANGLE VALIDATION")
        print("=" * 75)

        results = {}

        for phase_sign in (-1, 1):

            sign_name = (
                "negative_phase"
                if phase_sign == -1
                else "positive_phase"
            )

            results[sign_name] = {}

            for convention in ("direct", "conjugated"):

                result = self.evaluate_convention(
                    phase_sign=phase_sign,
                    convention_name=convention
                )

                results[sign_name][convention] = result

        output = {
            "experiment": "004C.7",
            "title": "Physical Angle-to-Beam Validation",
            "num_antennas": self.num_antennas,
            "num_beams": self.num_beams,
            "array_axis": self.array_axis,
            "carrier_frequency_hz": self.carrier_frequency,
            "wavelength_m": self.wavelength,
            "spacing_wavelengths": self.spacing,
            "results": results
        }

        output_path = (
            self.results_dir /
            "physical_angle_validation.json"
        )

        with open(output_path, "w") as file:
            json.dump(output, file, indent=4)

        print("\n")
        print("=" * 75)
        print("EXPERIMENT 004C.7 COMPLETED")
        print("=" * 75)

        print("Saved:", output_path)


if __name__ == "__main__":

    validator = PhysicalAngleValidator()
    validator.run()