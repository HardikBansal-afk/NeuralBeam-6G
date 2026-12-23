import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from neuralbeam.simulation.cdl_spatial_validation import CDLSpatialValidator


class OFDMBeamformingSimulator:
    """
    Frequency-selective receive beamforming simulator using a CDL channel.

    Channel convention:
        H[a, k, t] = sum_p h[a, p, t] * exp(-j 2 pi f_k tau[p])

    The codebook stores steering vectors w_b. Receive matched-filter
    beamforming is therefore w_b^H H, implemented with conj(codebook).
    """

    def __init__(self):
        self.carrier_frequency = 3.5e9
        self.num_tx_antennas = 64
        self.fft_size = 256
        self.num_active_subcarriers = 200
        self.subcarrier_spacing = 15e3
        self.num_time_steps = 200
        self.device = torch.device("cpu")

        self.output_dir = Path("results")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.channel_simulator = CDLSpatialValidator()

        self.configure_subcarriers(
            num_active_subcarriers=self.num_active_subcarriers,
            subcarrier_spacing=self.subcarrier_spacing,
            fft_size=self.fft_size,
        )

    def configure_subcarriers(
        self,
        num_active_subcarriers=200,
        subcarrier_spacing=15e3,
        fft_size=256,
    ):
        if num_active_subcarriers <= 0 or num_active_subcarriers % 2:
            raise ValueError("num_active_subcarriers must be a positive even number.")
        if num_active_subcarriers > fft_size:
            raise ValueError("Active subcarriers cannot exceed FFT size.")
        if subcarrier_spacing <= 0:
            raise ValueError("subcarrier_spacing must be positive.")

        half = num_active_subcarriers // 2
        negative_bins = np.arange(-half, 0)
        positive_bins = np.arange(1, half + 1)
        indices = np.concatenate((negative_bins, positive_bins))

        if np.any(indices < -(fft_size // 2)) or np.any(indices >= fft_size // 2):
            raise ValueError("Subcarrier indices fall outside the configured FFT range.")

        self.num_active_subcarriers = int(num_active_subcarriers)
        self.subcarrier_spacing = float(subcarrier_spacing)
        self.fft_size = int(fft_size)
        self.subcarrier_indices = indices
        self.subcarrier_frequencies = indices * self.subcarrier_spacing

    def generate_channel(self):
        print("\nGenerating CDL-A channel...")
        h, tau = self.channel_simulator.simulate()
        print("Channel coefficient shape:", tuple(h.shape))
        print("Path delay shape:", tuple(tau.shape))
        return h, tau

    def calculate_frequency_response(
        self,
        h,
        tau,
        batch_index=0,
        subcarrier_chunk_size=16,
    ):
        """
        Returns H with shape [antennas, subcarriers, time].
        """
        if h.ndim != 7 or tau.ndim != 4:
            raise ValueError(
                f"Unexpected input dimensions: h={tuple(h.shape)}, tau={tuple(tau.shape)}"
            )
        if not 0 <= batch_index < h.shape[0] or batch_index >= tau.shape[0]:
            raise IndexError("batch_index is outside the channel batch.")
        if subcarrier_chunk_size <= 0:
            raise ValueError("subcarrier_chunk_size must be positive.")

        channel = h[batch_index, 0, 0, 0, :, :, :].to(torch.complex64)
        delays = tau[batch_index, 0, 0, :].to(
            device=channel.device, dtype=torch.float32
        )

        if channel.shape[1] != delays.numel():
            raise ValueError("Path coefficient and path delay dimensions do not match.")

        frequencies = torch.as_tensor(
            self.subcarrier_frequencies,
            dtype=torch.float32,
            device=channel.device,
        )

        num_antennas, num_paths, num_times = channel.shape
        response = torch.empty(
            (num_antennas, frequencies.numel(), num_times),
            dtype=torch.complex64,
            device=channel.device,
        )

        for start in range(0, frequencies.numel(), subcarrier_chunk_size):
            end = min(start + subcarrier_chunk_size, frequencies.numel())
            freq_chunk = frequencies[start:end]

            phase = torch.exp(
                -2j * torch.pi * delays[:, None] * freq_chunk[None, :]
            )
            response[:, start:end, :] = torch.einsum(
                "apt,pk->akt", channel, phase
            )

        return response

    def validate_frequency_response(self, h, tau, frequency_response, batch_index=0):
        channel = h[batch_index, 0, 0, 0, :, :, :]
        delays = tau[batch_index, 0, 0, :]

        if frequency_response.shape != (
            channel.shape[0],
            len(self.subcarrier_frequencies),
            channel.shape[-1],
        ):
            raise AssertionError("Frequency-response tensor has an unexpected shape.")

        test_cases = [
            (0, 0, 0),
            (min(10, channel.shape[0] - 1), min(50, len(self.subcarrier_frequencies) - 1),
             min(25, channel.shape[-1] - 1)),
            (channel.shape[0] // 2, len(self.subcarrier_frequencies) // 2,
             channel.shape[-1] // 2),
            (channel.shape[0] - 1, len(self.subcarrier_frequencies) - 1,
             channel.shape[-1] - 1),
        ]

        max_error = 0.0
        for antenna, subcarrier, time_index in test_cases:
            frequency = float(self.subcarrier_frequencies[subcarrier])
            direct = torch.sum(
                channel[antenna, :, time_index]
                * torch.exp(-2j * torch.pi * frequency * delays)
            )
            calculated = frequency_response[antenna, subcarrier, time_index]
            max_error = max(max_error, torch.abs(direct - calculated).item())

        finite = bool(torch.isfinite(frequency_response).all())
        print("\nFrequency-response validation")
        print("Maximum absolute error:", max_error)
        print("All values finite:", finite)

        if max_error >= 1e-4 or not finite:
            raise AssertionError("Frequency-response validation failed.")

        print("FREQUENCY RESPONSE VALIDATION PASSED")
        return max_error

    def _get_codebook(self, device):
        codebook = torch.as_tensor(
            self.channel_simulator.codebook,
            dtype=torch.complex64,
            device=device,
        )
        if codebook.ndim != 2:
            raise ValueError("Codebook must have shape [beams, antennas].")
        if codebook.shape[1] != self.num_tx_antennas:
            raise ValueError(
                f"Expected {self.num_tx_antennas} codebook antennas, "
                f"received {codebook.shape[1]}."
            )
        if not bool(torch.isfinite(codebook).all()):
            raise ValueError("Codebook contains non-finite values.")
        return codebook

    def validate_beamforming_convention(self, codebook=None, atol=1e-5):
        """
        Check that conjugated codebook multiplication gives unit self-response.
        This checks the codebook algebra; physical angular alignment still
        depends on the CDL array-coordinate convention.
        """
        if codebook is None:
            codebook = self._get_codebook(self.device)

        norms = torch.linalg.vector_norm(codebook, dim=1)
        matched = torch.einsum("ba,ba->b", torch.conj(codebook), codebook)
        direct = torch.einsum("ba,ba->b", codebook, codebook)

        if not torch.allclose(norms, torch.ones_like(norms), atol=atol):
            raise AssertionError("Codebook vectors are not unit norm.")
        if not torch.allclose(
            matched, torch.ones_like(matched, dtype=torch.complex64), atol=atol
        ):
            raise AssertionError("Matched-filter self-response is not unity.")

        print("\nBeamforming convention validation")
        print("Minimum/maximum codebook norm:",
              norms.min().item(), norms.max().item())
        print("Minimum matched-filter self-response:",
              torch.abs(matched).min().item())
        print("Maximum direct self-response:",
              torch.abs(direct).max().item())
        print("CONJUGATED MATCHED-FILTER CONVENTION VALIDATED")
        return {
            "minimum_codebook_norm": norms.min().item(),
            "maximum_codebook_norm": norms.max().item(),
            "minimum_matched_response": torch.abs(matched).min().item(),
            "maximum_direct_response": torch.abs(direct).max().item(),
        }

    def calculate_beamforming(self, frequency_response):
        """
        Receive matched-filter beamforming.

        frequency_response: [antennas, subcarriers, time]
        Returns:
            beam_power:   [beams, subcarriers, time]
            optimal_beams: [subcarriers, time]
            optimal_power: [subcarriers, time]
        """
        if frequency_response.ndim != 3:
            raise ValueError("frequency_response must have shape [A, K, T].")
        if not bool(torch.isfinite(frequency_response).all()):
            raise ValueError("frequency_response contains non-finite values.")

        codebook = self._get_codebook(frequency_response.device)
        if frequency_response.shape[0] != codebook.shape[1]:
            raise ValueError("Channel antenna dimension does not match codebook.")

        self.validate_beamforming_convention(codebook)

        beam_response = torch.einsum(
            "ba,akt->bkt",
            torch.conj(codebook),
            frequency_response,
        )
        beam_power = torch.abs(beam_response).square()

        optimal_beams = torch.argmax(beam_power, dim=0)
        optimal_power = torch.amax(beam_power, dim=0)

        return beam_power, optimal_beams, optimal_power

    def calculate_wideband_beamforming(self, beam_power):
        """
        Offline oracle common beam: selects one beam using the complete
        subcarrier/time observation window. This is not a causal policy.
        """
        if beam_power.ndim != 3:
            raise ValueError("beam_power must have shape [beams, subcarriers, time].")
        if not bool(torch.isfinite(beam_power).all()):
            raise ValueError("beam_power contains non-finite values.")

        average_beam_power = torch.mean(beam_power, dim=(1, 2))
        common_beam_index = int(torch.argmax(average_beam_power).item())
        common_power = beam_power[common_beam_index, :, :]

        return common_beam_index, average_beam_power, common_power

    def calculate_subcarrier_beam_dispersion(self, optimal_beams):
        """
        At each time sample, compute 1 - dominant-beam occupancy across
        subcarriers. This is frequency dispersion, not temporal switching.
        """
        if optimal_beams.ndim != 2:
            raise ValueError("optimal_beams must have shape [subcarriers, time].")

        num_subcarriers, num_times = optimal_beams.shape
        if num_subcarriers == 0 or num_times == 0:
            raise ValueError("optimal_beams cannot have an empty dimension.")

        num_beams = int(torch.max(optimal_beams).item()) + 1
        dispersion = []

        for time_index in range(num_times):
            counts = torch.bincount(
                optimal_beams[:, time_index].to(torch.int64),
                minlength=num_beams,
            )
            dominant_fraction = torch.max(counts).to(torch.float32) / num_subcarriers
            dispersion.append(1.0 - dominant_fraction.item())

        return np.asarray(dispersion, dtype=np.float64)

    def calculate_beam_disagreement(self, optimal_beams):
        """Backward-compatible alias for subcarrier beam dispersion."""
        return self.calculate_subcarrier_beam_dispersion(optimal_beams)

    @staticmethod
    def evaluate_wideband_performance(optimal_power, common_power):
        if optimal_power.shape != common_power.shape:
            raise ValueError("Oracle and common-beam power tensors must have equal shapes.")

        optimal_average = torch.mean(optimal_power).item()
        common_average = torch.mean(common_power).item()

        eps = 1e-12
        power_loss_percent = (
            (optimal_average - common_average) / max(optimal_average, eps)
        ) * 100.0
        power_loss_db = 10.0 * np.log10(
            max(optimal_average, eps) / max(common_average, eps)
        )

        return {
            "per_subcarrier_oracle_average_power": float(optimal_average),
            "offline_common_beam_average_power": float(common_average),
            "common_beam_power_loss_percent": float(power_loss_percent),
            "common_beam_power_loss_db": float(power_loss_db),
        }

    def plot_beamforming_results(self, optimal_beams, optimal_power, dispersion):
        beams = optimal_beams.detach().cpu().numpy()
        power = optimal_power.detach().cpu().numpy()

        fig, ax = plt.subplots(figsize=(12, 6))
        im = ax.imshow(beams, aspect="auto", origin="lower", interpolation="nearest")
        ax.set_xlabel("Time sample")
        ax.set_ylabel("Subcarrier index")
        ax.set_title("Per-Subcarrier Optimal Beam Selection")
        fig.colorbar(im, ax=ax, label="Beam index")
        fig.tight_layout()
        fig.savefig(self.output_dir / "ofdm_beam_selection.png", dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(12, 6))
        im = ax.imshow(
            10.0 * np.log10(power + 1e-12),
            aspect="auto",
            origin="lower",
            interpolation="nearest",
        )
        ax.set_xlabel("Time sample")
        ax.set_ylabel("Subcarrier index")
        ax.set_title("Per-Subcarrier Oracle Beam Power")
        fig.colorbar(im, ax=ax, label="Relative beam power (dB)")
        fig.tight_layout()
        fig.savefig(self.output_dir / "ofdm_beam_power.png", dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(np.arange(len(dispersion)), dispersion)
        ax.set_xlabel("Time sample")
        ax.set_ylabel("Subcarrier beam dispersion")
        ax.set_title("Frequency-Dependent Beam Dispersion")
        ax.grid(True)
        fig.tight_layout()
        fig.savefig(self.output_dir / "ofdm_subcarrier_beam_dispersion.png", dpi=200)
        plt.close(fig)

    def run(self):
        print("\nNEURALBEAM 6G")
        print("=" * 60)
        print("Experiment 004C: OFDM Frequency-Selective Beamforming")

        h, tau = self.generate_channel()

        frequency_response = self.calculate_frequency_response(h, tau)
        print("\nFrequency response shape:", tuple(frequency_response.shape))
        numerical_error = self.validate_frequency_response(
            h, tau, frequency_response
        )

        beam_power, optimal_beams, optimal_power = self.calculate_beamforming(
            frequency_response
        )

        common_beam, average_beam_power, common_power = (
            self.calculate_wideband_beamforming(beam_power)
        )

        dispersion = self.calculate_subcarrier_beam_dispersion(optimal_beams)
        metrics = self.evaluate_wideband_performance(optimal_power, common_power)
        metrics["frequency_response_max_absolute_error"] = float(numerical_error)
        metrics["common_beam_index"] = int(common_beam)
        metrics["unique_optimal_beams"] = int(torch.unique(optimal_beams).numel())
        metrics["mean_subcarrier_beam_dispersion"] = float(np.mean(dispersion))
        metrics["maximum_subcarrier_beam_dispersion"] = float(np.max(dispersion))
        metrics["baseline_type"] = "offline_oracle_common_beam"

        print("\nRESULTS")
        print("-" * 60)
        for key, value in metrics.items():
            print(f"{key}: {value}")

        self.plot_beamforming_results(optimal_beams, optimal_power, dispersion)

        with open(self.output_dir / "ofdm_beamforming_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

        print("\nEXPERIMENT 004C COMPLETED")
        return {
            "frequency_response": frequency_response,
            "beam_power": beam_power,
            "optimal_beams": optimal_beams,
            "optimal_power": optimal_power,
            "common_beam": common_beam,
            "common_power": common_power,
            "subcarrier_beam_dispersion": dispersion,
            "metrics": metrics,
        }


if __name__ == "__main__":
    simulator = OFDMBeamformingSimulator()
    simulator.run()
