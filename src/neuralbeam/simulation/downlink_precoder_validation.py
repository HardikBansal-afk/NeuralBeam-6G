import json
from pathlib import Path

import numpy as np
import torch

from sionna.phy.channel.tr38901 import (
    CDL,
    AntennaArray
)


class DownlinkPrecoderValidator:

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

        self.num_subcarriers = 200
        self.subcarrier_spacing = 15e3

        self.results_dir = Path("results")
        self.results_dir.mkdir(exist_ok=True)

        torch.manual_seed(42)
        np.random.seed(42)

        self._initialize_arrays()
        self._initialize_cdl()
        self._generate_channel()
        self._initialize_codebook()

    # ---------------------------------------------------------
    # 1. Initialize arrays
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

        self.array_axis = int(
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
            self.positions_lambda[:, self.array_axis]
        )

        print("\nARRAY CONFIGURATION")
        print("-" * 65)

        print("BS antennas:", self.num_antennas)
        print("Array axis:", ["x", "y", "z"][self.array_axis])
        print("Carrier frequency:", self.carrier_frequency)
        print("Wavelength:", self.wavelength)
        print("Spacing:", self.spacing, "wavelengths")

    # ---------------------------------------------------------
    # 2. Initialize CDL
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

        print("\nCHANNEL CONFIGURATION")
        print("-" * 65)

        print("Model: CDL-A")
        print("Direction: downlink")
        print("Batch size:", self.batch_size)

    # ---------------------------------------------------------
    # 3. Generate CDL channel
    # ---------------------------------------------------------

    def _generate_channel(self):

        self.h, self.tau = self.cdl(
            batch_size=self.batch_size,
            num_time_steps=self.num_time_steps,
            sampling_frequency=self.sampling_frequency
        )

        self.h_np = self.h.detach().cpu().numpy()

        self.tau_np = self.tau.detach().cpu().numpy()

        print("\nCHANNEL OUTPUT")
        print("-" * 65)

        print("h shape:", self.h_np.shape)
        print("tau shape:", self.tau_np.shape)

        if self.h_np.shape[4] != self.num_antennas:
            raise ValueError(
                "Unexpected transmit antenna dimension."
            )

        if self.h_np.shape[2] != 1:
            raise ValueError(
                "Expected one receive antenna."
            )

        print("CHANNEL DIMENSIONS VALIDATED")

    # ---------------------------------------------------------
    # 4. Construct beam codebook
    # ---------------------------------------------------------

    def _initialize_codebook(self):

        self.u_grid = np.linspace(
            -0.95,
            0.95,
            self.num_beams
        )

        # Candidate transmit beamforming vectors.
        #
        # Each row represents one normalized beam vector.
        #
        # f_b[n] = exp(-j*2*pi*u_b*n)/sqrt(N)

        self.codebook_direct = np.exp(
            -2j * np.pi *
            self.u_grid[:, None] *
            self.axis_positions[None, :]
        ) / np.sqrt(self.num_antennas)

        self.codebook_conjugated = np.conj(
            self.codebook_direct
        )

        norms = np.linalg.norm(
            self.codebook_direct,
            axis=1
        )

        if not np.allclose(norms, 1.0, atol=1e-6):
            raise ValueError(
                "Beam codebook normalization failed."
            )

        print("\nCODEBOOK")
        print("-" * 65)

        print("Shape:", self.codebook_direct.shape)
        print("Minimum norm:", float(norms.min()))
        print("Maximum norm:", float(norms.max()))

        print("CODEBOOK VALIDATED")

    # ---------------------------------------------------------
    # 5. Calculate frequency-domain channel
    # ---------------------------------------------------------

    def _calculate_frequency_response(self):

        frequencies = (
            np.arange(
                -self.num_subcarriers // 2,
                self.num_subcarriers // 2
            )
            * self.subcarrier_spacing
        )

        # Remove DC to match the earlier OFDM experiments.
        frequencies = frequencies[
            frequencies != 0
        ]

        self.frequencies = frequencies

        # Extract:
        # [batch, transmit antenna, path, time]

        channel = self.h_np[:, 0, 0, 0, :, :, :]

        # tau_np shape: [batch, rx, tx, path]
        # Extract delays as [batch, path].
        tau = self.tau_np[:, 0, 0, :]

        if tau.ndim != 2:
            raise ValueError(
                f"Expected tau shape [batch, path], got {tau.shape}"
            )

        if channel.ndim != 4:
            raise ValueError(
                f"Expected channel [batch, antenna, path, time], got {channel.shape}"
            )

        if channel.shape[0] != tau.shape[0]:
            raise ValueError("Channel and delay batch dimensions differ.")

        if channel.shape[2] != tau.shape[1]:
            raise ValueError("Channel and delay path dimensions differ.")

        # channel:   [B, A, 1, P, T]
        # tau:       [B, 1, 1, P, 1]
        # frequency: [1, 1, K, 1, 1]
        # phase:     [B, 1, K, P, 1]
        phase = np.exp(
            -2j * np.pi
            * tau[:, None, None, :, None]
            * frequencies[None, None, :, None, None]
        )

        # Sum over paths -> [B, A, K, T].
        response = np.sum(
            channel[:, :, None, :, :] * phase,
            axis=3
        )

        if not np.all(np.isfinite(response)):
            raise ValueError(
                "Non-finite frequency response detected."
            )

        self.frequency_response = response

        print("\nFREQUENCY RESPONSE")
        print("-" * 65)

        print(
            "Shape:",
            self.frequency_response.shape
        )

        print("Subcarriers:", len(self.frequencies))

        return response

    # ---------------------------------------------------------
    # 6. Downlink precoder operation
    # ---------------------------------------------------------

    def _calculate_beam_power(
        self,
        channel,
        codebook,
        method
    ):

        # channel shape:
        # [batch, antenna, subcarrier, time]

        # codebook shape:
        # [beam, antenna]

        if method == "einsum":

            received = np.einsum(
                "bakt,ma->bmkt",
                channel,
                codebook,
                optimize=True
            )

        elif method == "matrix":

            # Explicitly calculate h @ f for every beam.
            #
            # This independent implementation is used
            # to verify the einsum operation.

            batch_size = channel.shape[0]
            num_beams = codebook.shape[0]
            num_subcarriers = channel.shape[2]
            num_times = channel.shape[3]

            received = np.zeros(
                (
                    batch_size,
                    num_beams,
                    num_subcarriers,
                    num_times
                ),
                dtype=np.complex128
            )

            for batch in range(batch_size):

                for beam in range(num_beams):

                    received[batch, beam] = np.einsum(
                        "akt,a->kt",
                        channel[batch],
                        codebook[beam]
                    )

        else:
            raise ValueError("Unknown calculation method.")

        return np.abs(received) ** 2

    # ---------------------------------------------------------
    # 7. Compare both candidate precoders
    # ---------------------------------------------------------

    def _evaluate_precoders(self):

        channel = self._calculate_frequency_response()

        print("\nDOWNLINK PRECODER COMPARISON")
        print("=" * 70)

        results = {}

        candidates = {
            "direct": self.codebook_direct,
            "conjugated": self.codebook_conjugated
        }

        for name, codebook in candidates.items():

            power = self._calculate_beam_power(
                channel,
                codebook,
                method="einsum"
            )

            optimal_indices = np.argmax(
                power,
                axis=1
            )

            optimal_power = np.max(
                power,
                axis=1
            )

            mean_optimal_power = float(
                np.mean(optimal_power)
            )

            beam_distribution = np.bincount(
                optimal_indices.flatten(),
                minlength=self.num_beams
            )

            unique_beams = int(
                np.count_nonzero(beam_distribution)
            )

            results[name] = {
                "mean_optimal_power": mean_optimal_power,
                "unique_beams": unique_beams,
                "beam_distribution": beam_distribution.tolist(),
                "optimal_indices": optimal_indices.tolist()
            }

            print(f"\n{name.upper()} PRECODER")
            print("-" * 65)

            print(
                "Mean optimal beam power:",
                mean_optimal_power
            )

            print("Unique selected beams:", unique_beams)

        return results

    # ---------------------------------------------------------
    # 8. Independent numerical verification
    # ---------------------------------------------------------

    def _validate_matrix_operation(self):

        print("\nNUMERICAL OPERATION VALIDATION")
        print("-" * 65)

        channel = self.frequency_response[
            :2, :, :5, :10
        ]

        codebook = self.codebook_direct[:8]

        power_einsum = self._calculate_beam_power(
            channel,
            codebook,
            method="einsum"
        )

        power_matrix = self._calculate_beam_power(
            channel,
            codebook,
            method="matrix"
        )

        maximum_error = float(
            np.max(
                np.abs(
                    power_einsum - power_matrix
                )
            )
        )

        print("Einsum output shape:", power_einsum.shape)
        print("Matrix output shape:", power_matrix.shape)

        print("Maximum absolute error:", maximum_error)

        passed = np.allclose(
            power_einsum,
            power_matrix,
            rtol=1e-10,
            atol=1e-10
        )

        print(
            "MATRIX OPERATION:",
            "PASS" if passed else "FAIL"
        )

        if not passed:
            raise AssertionError(
                "Independent precoder implementations disagree."
            )

        return {
            "maximum_absolute_error": maximum_error,
            "passed": bool(passed)
        }

    # ---------------------------------------------------------
    # 9. Synthetic direction validation
    # ---------------------------------------------------------

    def _validate_synthetic_directions(self):

        print("\nSYNTHETIC DOWNLINK DIRECTION VALIDATION")
        print("-" * 65)

        test_angles = np.linspace(
            -70,
            70,
            29
        )

        records = []

        for angle in test_angles:

            u = np.sin(
                np.deg2rad(angle)
            )

            # Construct a downlink channel row vector
            # with positive spatial phase progression.
            #
            # It should be matched by the negative-phase
            # transmit steering vector.

            channel = np.exp(
                2j * np.pi *
                u *
                self.axis_positions
            )

            channel = channel / np.sqrt(
                self.num_antennas
            )

            # Downlink received signal: h @ f
            received = (
                self.codebook_direct @ channel
            )

            powers = np.abs(received) ** 2

            selected = int(
                np.argmax(powers)
            )

            selected_u = self.u_grid[selected]

            selected_angle = np.rad2deg(
                np.arcsin(selected_u)
            )

            error = abs(
                selected_angle - angle
            )

            records.append({
                "incident_angle_deg": float(angle),
                "selected_beam": selected,
                "selected_angle_deg": float(selected_angle),
                "angular_error_deg": float(error)
            })

        errors = np.array([
            item["angular_error_deg"]
            for item in records
        ])

        mean_error = float(np.mean(errors))
        max_error = float(np.max(errors))

        print("Test angles:", len(records))
        print("Mean angular error:", mean_error)
        print("Maximum angular error:", max_error)

        print(
            "Synthetic validation:",
            "PASS" if max_error < 5.0 else "REVIEW"
        )

        return {
            "mean_angular_error_deg": mean_error,
            "maximum_angular_error_deg": max_error,
            "records": records
        }

    # ---------------------------------------------------------
    # 10. Execute
    # ---------------------------------------------------------

    def run(self):

        print("\n")
        print("=" * 75)
        print("NEURALBEAM 6G — EXPERIMENT 004C.9")
        print("DOWNLINK PRECODER VALIDATION")
        print("=" * 75)

        precoder_results = self._evaluate_precoders()

        numerical_validation = (
            self._validate_matrix_operation()
        )

        synthetic_validation = (
            self._validate_synthetic_directions()
        )

        output = {
            "experiment": "004C.9",
            "title": "Downlink Precoder Validation",
            "channel_model": "CDL-A",
            "direction": "downlink",
            "num_antennas": self.num_antennas,
            "num_beams": self.num_beams,
            "carrier_frequency_hz": self.carrier_frequency,
            "spacing_wavelengths": self.spacing,
            "precoder_results": precoder_results,
            "numerical_validation": numerical_validation,
            "synthetic_validation": synthetic_validation
        }

        output_path = (
            self.results_dir /
            "downlink_precoder_validation.json"
        )

        with open(output_path, "w") as file:
            json.dump(output, file, indent=4)

        print("\n")
        print("=" * 75)
        print("EXPERIMENT 004C.9 COMPLETED")
        print("=" * 75)

        print("Results saved:", output_path)


if __name__ == "__main__":

    experiment = DownlinkPrecoderValidator()
    experiment.run()