"""
NeuralBeam 6G
Experiment 004C.10 — Beamforming Integration and Regression Testing

Purpose
-------
Integrate the validated Sionna CDL-A downlink channel, OFDM frequency
response, and 64-vector transmit codebook into one regression experiment.

Important interpretation
------------------------
The direct and conjugated codebooks are both evaluated. Their equal
maximum-beam power is expected because conjugation mirrors the codebook
direction grid. This experiment does NOT infer Sionna's physical phase
convention from power equality.

The frequency grid contains exactly 200 active subcarriers:
-100,...,-1,+1,...,+100, with DC excluded.
"""

import json
from pathlib import Path

import numpy as np
import torch

from sionna.phy.channel.tr38901 import CDL, AntennaArray


class BeamformingIntegrationRegression:

    def __init__(self):
        self.num_antennas = 64
        self.num_beams = 64
        self.carrier_frequency = 3.5e9
        self.delay_spread = 100e-9
        self.speed_of_light = 299792458.0
        self.wavelength = self.speed_of_light / self.carrier_frequency
        self.spacing_wavelengths = 0.5

        self.batch_size = 8
        self.num_time_steps = 200
        self.channel_sampling_frequency = 10e3

        self.num_active_subcarriers = 200
        self.subcarrier_spacing = 15e3

        self.seed = 41010
        self.results_dir = Path("results")
        self.results_dir.mkdir(parents=True, exist_ok=True)

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self._initialize_arrays()
        self._initialize_channel_model()
        self._generate_channel()
        self._initialize_codebooks()

    def _initialize_arrays(self):
        self.bs_array = AntennaArray(
            num_rows=1,
            num_cols=self.num_antennas,
            polarization="single",
            polarization_type="V",
            antenna_pattern="38.901",
            carrier_frequency=self.carrier_frequency,
            horizontal_spacing=self.spacing_wavelengths,
            device="cpu",
        )

        self.ut_array = AntennaArray(
            num_rows=1,
            num_cols=1,
            polarization="single",
            polarization_type="V",
            antenna_pattern="38.901",
            carrier_frequency=self.carrier_frequency,
            horizontal_spacing=self.spacing_wavelengths,
            device="cpu",
        )

        positions = self.bs_array.ant_pos
        if isinstance(positions, torch.Tensor):
            positions = positions.detach().cpu().numpy()

        self.positions_m = np.asarray(positions, dtype=np.float64)
        spans = np.ptp(self.positions_m, axis=0)
        self.array_axis = int(np.argmax(spans))

        positions_lambda = self.positions_m / self.wavelength
        positions_lambda -= np.mean(positions_lambda, axis=0)
        self.axis_positions = positions_lambda[:, self.array_axis]

        measured_spacing = np.diff(np.sort(self.axis_positions))
        if not np.allclose(
            measured_spacing,
            self.spacing_wavelengths,
            atol=1e-5,
        ):
            raise ValueError(
                "Array spacing validation failed: "
                f"expected {self.spacing_wavelengths} lambda, "
                f"got range [{measured_spacing.min()}, "
                f"{measured_spacing.max()}]"
            )

        print("\nARRAY VALIDATION")
        print("-" * 65)
        print("Transmit antennas:", self.num_antennas)
        print("Array axis:", ["x", "y", "z"][self.array_axis])
        print("Measured spacing (lambda):", float(np.mean(measured_spacing)))
        print("Array geometry: PASS")

    def _initialize_channel_model(self):
        self.cdl = CDL(
            model="A",
            delay_spread=self.delay_spread,
            carrier_frequency=self.carrier_frequency,
            ut_array=self.ut_array,
            bs_array=self.bs_array,
            direction="downlink",
            min_speed=3.0,
            max_speed=30.0,
            device="cpu",
        )

    def _generate_channel(self):
        self.h, self.tau = self.cdl(
            batch_size=self.batch_size,
            num_time_steps=self.num_time_steps,
            sampling_frequency=self.channel_sampling_frequency,
        )

        self.h_np = self.h.detach().cpu().numpy()
        self.tau_np = self.tau.detach().cpu().numpy()

        expected_h = (
            self.batch_size, 1, 1, 1,
            self.num_antennas, 23, self.num_time_steps
        )
        expected_tau = (self.batch_size, 1, 1, 23)

        if self.h_np.shape != expected_h:
            raise ValueError(
                f"Unexpected channel shape {self.h_np.shape}; "
                f"expected {expected_h}"
            )
        if self.tau_np.shape != expected_tau:
            raise ValueError(
                f"Unexpected delay shape {self.tau_np.shape}; "
                f"expected {expected_tau}"
            )
        if not np.isfinite(self.h_np).all():
            raise ValueError("Channel contains non-finite values.")
        if not np.isfinite(self.tau_np).all():
            raise ValueError("Path delays contain non-finite values.")

        print("\nCHANNEL VALIDATION")
        print("-" * 65)
        print("h:", self.h_np.shape)
        print("tau:", self.tau_np.shape)
        print("CDL-A downlink channel: PASS")

    def _initialize_codebooks(self):
        # Exactly 64 uniformly spaced direction-cosine samples.
        self.u_grid = np.linspace(-0.95, 0.95, self.num_beams)

        self.codebook_direct = np.exp(
            -2j * np.pi
            * self.u_grid[:, None]
            * self.axis_positions[None, :]
        ) / np.sqrt(self.num_antennas)

        self.codebook_conjugated = np.conj(self.codebook_direct)

        norms = np.linalg.norm(self.codebook_direct, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-10):
            raise ValueError("Codebook vectors are not unit norm.")

        # Symmetric grid means conjugation should reverse beam order.
        mirrored = self.codebook_direct[::-1]
        mirror_error = float(
            np.max(np.abs(self.codebook_conjugated - mirrored))
        )
        if mirror_error > 1e-10:
            raise ValueError(
                f"Conjugate/mirror codebook check failed: {mirror_error}"
            )

        self.codebook_mirror_error = mirror_error

        print("\nCODEBOOK VALIDATION")
        print("-" * 65)
        print("Codebook shape:", self.codebook_direct.shape)
        print("Norm range:", float(norms.min()), float(norms.max()))
        print("Conjugate/mirror max error:", mirror_error)
        print("Codebook validation: PASS")

    def _frequency_grid(self):
        negative = np.arange(
            -self.num_active_subcarriers // 2, 0
        )
        positive = np.arange(
            1, self.num_active_subcarriers // 2 + 1
        )
        indices = np.concatenate((negative, positive))

        if len(indices) != self.num_active_subcarriers:
            raise ValueError("Active-subcarrier count is incorrect.")
        if np.any(indices == 0):
            raise ValueError("DC must not be in the active-subcarrier grid.")

        return indices * self.subcarrier_spacing

    def _calculate_frequency_response(self):
        frequencies = self._frequency_grid()

        # h: [B, 1, 1, 1, A, P, T]
        # channel: [B, A, P, T]
        channel = self.h_np[:, 0, 0, 0, :, :, :]

        # tau: [B, 1, 1, P] -> [B, P]
        tau = self.tau_np[:, 0, 0, :]

        # phase: [B, 1, K, P, 1]
        phase = np.exp(
            -2j * np.pi
            * tau[:, None, None, :, None]
            * frequencies[None, None, :, None, None]
        )

        # channel expanded: [B, A, 1, P, T]
        # sum paths (axis 3) -> [B, A, K, T]
        response = np.sum(
            channel[:, :, None, :, :] * phase,
            axis=3,
        )

        expected = (
            self.batch_size,
            self.num_antennas,
            self.num_active_subcarriers,
            self.num_time_steps,
        )
        if response.shape != expected:
            raise ValueError(
                f"Frequency response shape {response.shape}; expected {expected}"
            )
        if not np.isfinite(response).all():
            raise ValueError("Frequency response contains non-finite values.")

        self.frequencies = frequencies
        self.frequency_response = response
        return response

    @staticmethod
    def _beam_power_einsum(channel, codebook):
        # h[b,a,k,t] * f[m,a] -> y[b,m,k,t] = sum_a h*f
        received = np.einsum(
            "bakt,ma->bmkt",
            channel,
            codebook,
            optimize=True,
        )
        return np.abs(received) ** 2

    @staticmethod
    def _beam_power_explicit(channel, codebook):
        # Deliberately explicit implementation for independent regression.
        batch_count, _, subcarrier_count, time_count = channel.shape
        beam_count = codebook.shape[0]

        received = np.empty(
            (batch_count, beam_count, subcarrier_count, time_count),
            dtype=np.complex128,
        )

        for batch_index in range(batch_count):
            for beam_index in range(beam_count):
                received[batch_index, beam_index] = (
                    channel[batch_index].transpose(1, 2, 0)
                    @ codebook[beam_index]
                )

        return np.abs(received) ** 2

    def _validate_matrix_operation(self, response):
        # Use all 64 beams, all 8 batches, but a representative
        # subset of subcarriers and time samples for the slow loop.
        test_channel = response[:, :, ::20, ::20]
        test_codebook = self.codebook_direct

        fast_power = self._beam_power_einsum(
            test_channel, test_codebook
        )
        explicit_power = self._beam_power_explicit(
            test_channel, test_codebook
        )

        max_error = float(np.max(np.abs(fast_power - explicit_power)))
        passed = bool(np.allclose(
            fast_power,
            explicit_power,
            rtol=1e-10,
            atol=1e-10,
        ))

        if not passed:
            raise AssertionError(
                f"Matrix regression failed; max error={max_error}"
            )

        return {
            "passed": passed,
            "maximum_absolute_power_error": max_error,
            "batches_checked": int(test_channel.shape[0]),
            "beams_checked": int(test_codebook.shape[0]),
            "subcarriers_checked": int(test_channel.shape[2]),
            "time_samples_checked": int(test_channel.shape[3]),
        }

    def _evaluate_codebook(self, response, codebook):
        power = self._beam_power_einsum(response, codebook)

        # power shape: [B, M, K, T]
        optimal_indices = np.argmax(power, axis=1)
        optimal_power = np.max(power, axis=1)

        # One common beam per batch, selected using the complete
        # frequency/time observation window (offline diagnostic).
        mean_power_per_beam = np.mean(power, axis=(2, 3))
        common_indices = np.argmax(mean_power_per_beam, axis=1)

        common_power = np.empty(
            (self.batch_size, self.num_active_subcarriers,
             self.num_time_steps),
            dtype=np.float64,
        )

        for batch_index, beam_index in enumerate(common_indices):
            common_power[batch_index] = power[batch_index, beam_index]

        oracle_average = float(np.mean(optimal_power))
        common_average = float(np.mean(common_power))

        if oracle_average <= 0 or common_average <= 0:
            raise ValueError("Non-positive beam power encountered.")

        loss_db = float(
            10.0 * np.log10(oracle_average / common_average)
        )

        distribution = np.bincount(
            optimal_indices.ravel(),
            minlength=self.num_beams,
        )
        probabilities = distribution[distribution > 0] / distribution.sum()
        entropy_bits = float(
            -np.sum(probabilities * np.log2(probabilities))
        )

        return {
            "mean_oracle_power": oracle_average,
            "mean_common_beam_power": common_average,
            "common_beam_power_loss_db": loss_db,
            "common_beam_indices_per_batch": common_indices.astype(int).tolist(),
            "unique_optimal_beams": int(np.count_nonzero(distribution)),
            "beam_entropy_bits": entropy_bits,
            "optimal_beam_distribution": distribution.astype(int).tolist(),
            "optimal_beam_indices_shape": list(optimal_indices.shape),
        }

    def run(self):
        print("\n" + "=" * 75)
        print("NEURALBEAM 6G — EXPERIMENT 004C.10")
        print("BEAMFORMING INTEGRATION AND REGRESSION TESTING")
        print("=" * 75)

        response = self._calculate_frequency_response()

        print("\nOFDM FREQUENCY RESPONSE")
        print("-" * 65)
        print("Response shape:", response.shape)
        print("Active subcarriers:", len(self.frequencies))
        print("DC excluded:", bool(not np.any(self.frequencies == 0)))
        print(
            "Occupied edge-to-edge span (MHz):",
            float((self.frequencies.max() - self.frequencies.min()
                   + self.subcarrier_spacing) / 1e6),
        )

        matrix_validation = self._validate_matrix_operation(response)

        direct_results = self._evaluate_codebook(
            response, self.codebook_direct
        )
        conjugated_results = self._evaluate_codebook(
            response, self.codebook_conjugated
        )

        # For a symmetric direction grid, conjugation reverses beam order.
        direct_distribution = np.asarray(
            direct_results["optimal_beam_distribution"]
        )
        conjugated_distribution = np.asarray(
            conjugated_results["optimal_beam_distribution"]
        )
        distribution_mirror_error = int(
            np.max(np.abs(
                conjugated_distribution - direct_distribution[::-1]
            ))
        )

        # Compare maximum beam power per sample. The maximum over a
        # conjugated symmetric codebook must match the direct codebook.
        direct_power = self._beam_power_einsum(
            response, self.codebook_direct
        )
        conjugated_power = self._beam_power_einsum(
            response, self.codebook_conjugated
        )

        max_direct = np.max(direct_power, axis=1)
        max_conjugated = np.max(conjugated_power, axis=1)

        max_power_difference = float(
            np.max(np.abs(max_direct - max_conjugated))
        )
        max_power_equivalent = bool(np.allclose(
            max_direct,
            max_conjugated,
            rtol=1e-10,
            atol=1e-10,
        ))

        if not max_power_equivalent:
            raise AssertionError(
                "Direct/conjugated codebook maximum powers disagree."
            )

        # Determinism regression: repeat the same operation on the same
        # fixed channel tensor and require bit-identical NumPy outputs.
        repeated_power = self._beam_power_einsum(
            response, self.codebook_direct
        )
        deterministic = bool(np.array_equal(direct_power, repeated_power))

        if not deterministic:
            raise AssertionError(
                "Repeated beam-power calculation was not deterministic."
            )

        results = {
            "experiment": "004C.10",
            "title": "Beamforming Integration and Regression Testing",
            "seed": self.seed,
            "channel": {
                "model": "CDL-A",
                "direction": "downlink",
                "batch_size": self.batch_size,
                "num_tx_antennas": self.num_antennas,
                "num_paths": int(self.h_np.shape[5]),
                "num_time_steps": self.num_time_steps,
                "sampling_frequency_hz": self.channel_sampling_frequency,
                "h_shape": list(self.h_np.shape),
                "tau_shape": list(self.tau_np.shape),
            },
            "ofdm": {
                "active_subcarriers": self.num_active_subcarriers,
                "dc_excluded": True,
                "subcarrier_spacing_hz": self.subcarrier_spacing,
                "frequency_response_shape": list(response.shape),
                "minimum_frequency_hz": float(self.frequencies.min()),
                "maximum_frequency_hz": float(self.frequencies.max()),
            },
            "codebook": {
                "num_beams": self.num_beams,
                "num_antennas": self.num_antennas,
                "spacing_wavelengths": self.spacing_wavelengths,
                "unit_norm": True,
                "conjugate_mirror_max_error": self.codebook_mirror_error,
            },
            "matrix_operation_validation": matrix_validation,
            "direct_codebook": direct_results,
            "conjugated_codebook": conjugated_results,
            "regression_checks": {
                "direct_conjugated_max_power_equivalent": max_power_equivalent,
                "maximum_absolute_max_power_difference": max_power_difference,
                "beam_distribution_mirror_max_count_error": distribution_mirror_error,
                "repeated_calculation_deterministic": deterministic,
            },
            "physical_phase_convention": {
                "status": "NOT_DETERMINED_BY_THIS_EXPERIMENT",
                "explanation": (
                    "Equal maximum power and mirrored beam distributions "
                    "verify codebook symmetry, not Sionna's physical "
                    "spatial phase convention."
                ),
            },
        }

        output_path = (
            self.results_dir / "beamforming_integration_regression.json"
        )
        with output_path.open("w") as file:
            json.dump(results, file, indent=2)

        print("\nREGRESSION SUMMARY")
        print("-" * 65)
        print("Matrix operation:", "PASS" if matrix_validation["passed"] else "FAIL")
        print(
            "Direct/conjugated maximum power:",
            "PASS" if max_power_equivalent else "FAIL",
        )
        print("Maximum power difference:", max_power_difference)
        print("Beam distribution mirror count error:", distribution_mirror_error)
        print("Repeated calculation deterministic:", deterministic)
        print("Physical phase convention: NOT DETERMINED")

        print("\nDIRECT CODEBOOK")
        print("Mean oracle power:", direct_results["mean_oracle_power"])
        print("Common beam loss (dB):", direct_results["common_beam_power_loss_db"])
        print("Unique optimal beams:", direct_results["unique_optimal_beams"])

        print("\nCONJUGATED CODEBOOK")
        print("Mean oracle power:", conjugated_results["mean_oracle_power"])
        print("Common beam loss (dB):", conjugated_results["common_beam_power_loss_db"])
        print("Unique optimal beams:", conjugated_results["unique_optimal_beams"])

        print("\nSaved:", output_path)
        print("EXPERIMENT 004C.10 REGRESSION RUN COMPLETED")


if __name__ == "__main__":
    BeamformingIntegrationRegression().run()
