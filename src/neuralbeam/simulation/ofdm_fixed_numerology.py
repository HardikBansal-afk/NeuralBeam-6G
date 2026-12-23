import json
import numpy as np
import torch
import matplotlib.pyplot as plt

from pathlib import Path

from neuralbeam.simulation.cdl_spatial_validation import (
    CDLSpatialValidator
)


class FixedNumerologyExperiment:

    def __init__(self):

        # =========================================
        # Reproducibility
        # =========================================

        self.seed = 42

        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        # =========================================
        # Experiment configuration
        # =========================================

        self.num_realizations = 30

        self.bandwidths_mhz = [3, 6, 12, 24]

        self.subcarrier_spacing = 15e3

        self.time_steps = 200

        self.output_dir = Path("results")
        self.output_dir.mkdir(exist_ok=True)

        self.device = "cpu"

        # =========================================
        # Bandwidth configurations
        # =========================================

        self.configurations = {
            3: {
                "active_subcarriers": 200,
                "fft_size": 256
            },
            6: {
                "active_subcarriers": 400,
                "fft_size": 512
            },
            12: {
                "active_subcarriers": 800,
                "fft_size": 1024
            },
            24: {
                "active_subcarriers": 1600,
                "fft_size": 2048
            }
        }

        # =========================================
        # Initialize channel simulator
        # =========================================

        self.simulator = CDLSpatialValidator()

        # Generate only the number of realizations
        # required for this experiment.

        self.simulator.batch_size = self.num_realizations

        self.num_antennas = self.simulator.num_antennas

        self.codebook = torch.tensor(
            self.simulator.codebook,
            dtype=torch.complex64,
            device=self.device
        )

        print("\nNEURALBEAM 6G")

        print("=" * 65)

        print("Experiment 004C.6: Fixed-Numerology Bandwidth Ablation")

        print("=" * 65)

        print("Random seed:", self.seed)
        print("Channel realizations:", self.num_realizations)
        print("Subcarrier spacing:", self.subcarrier_spacing / 1000, "kHz")
        print("Bandwidths:", self.bandwidths_mhz, "MHz")
        print("Antennas:", self.num_antennas)

    # =============================================
    # Generate paired channel realizations
    # =============================================

    def generate_channel(self):

        print("\nGenerating paired CDL-A channel realizations...")

        h, tau = self.simulator.simulate()

        print("Channel shape:", tuple(h.shape))
        print("Delay shape:", tuple(tau.shape))

        assert h.shape[0] == self.num_realizations

        return h, tau

    # =============================================
    # Generate OFDM subcarrier frequencies
    # =============================================

    def generate_subcarrier_frequencies(self, bandwidth_mhz):

        config = self.configurations[bandwidth_mhz]

        num_active = config["active_subcarriers"]
        fft_size = config["fft_size"]

        # Exclude DC and use symmetric positive
        # and negative frequency bins.

        half = num_active // 2

        negative_bins = np.arange(-half, 0)
        positive_bins = np.arange(1, half + 1)

        indices = np.concatenate(
            [negative_bins, positive_bins]
        )

        assert len(indices) == num_active
        assert 0 not in indices

        assert np.all(indices >= -fft_size // 2)
        assert np.all(indices < fft_size // 2)

        frequencies = (
            indices * self.subcarrier_spacing
        )

        return frequencies

    # =============================================
    # Calculate frequency response
    # =============================================

    def calculate_frequency_response(
        self,
        h,
        tau,
        batch_index,
        frequencies,
        chunk_size=32
    ):

        # Extract one channel realization.
        #
        # h:
        # [B, 1, 1, 1, antennas, paths, time]
        #
        # tau:
        # [B, 1, 1, paths]

        channel = h[
            batch_index,
            0,
            0,
            0,
            :,
            :,
            :
        ]

        delays = tau[
            batch_index,
            0,
            0,
            :
        ]

        channel = channel.to(torch.complex64)
        delays = delays.to(torch.float32)

        frequencies = torch.as_tensor(
            frequencies,
            dtype=torch.float32,
            device=channel.device
        )

        num_antennas, num_paths, num_times = channel.shape

        if len(delays) != num_paths:
            raise ValueError("Path and delay dimensions do not match.")

        num_subcarriers = len(frequencies)

        response = torch.empty(
            (
                num_antennas,
                num_subcarriers,
                num_times
            ),
            dtype=torch.complex64,
            device=channel.device
        )

        # Process frequency bins in chunks.

        for start in range(0, num_subcarriers, chunk_size):

            end = min(start + chunk_size, num_subcarriers)

            frequency_chunk = frequencies[start:end]

            phase = torch.exp(
                -2j * torch.pi
                * delays[:, None]
                * frequency_chunk[None, :]
            )

            response_chunk = torch.einsum(
                "apt,pk->akt",
                channel,
                phase
            )

            response[:, start:end, :] = response_chunk

        return response

    # =============================================
    # Validate frequency response independently
    # =============================================

    def validate_frequency_response(
        self,
        h,
        tau,
        response,
        frequencies,
        batch_index
    ):

        channel = h[
            batch_index,
            0,
            0,
            0,
            :,
            :,
            :
        ]

        delays = tau[
            batch_index,
            0,
            0,
            :
        ]

        test_cases = [
            (0, 0, 0),
            (10, len(frequencies) // 4, 25),
            (32, len(frequencies) // 2, 100),
            (63, len(frequencies) - 1, 199)
        ]

        max_error = 0.0

        for antenna, subcarrier, time_index in test_cases:

            direct = torch.sum(
                channel[antenna, :, time_index]
                * torch.exp(
                    -2j * torch.pi
                    * frequencies[subcarrier]
                    * delays
                )
            )

            calculated = response[
                antenna,
                subcarrier,
                time_index
            ]

            error = torch.abs(direct - calculated).item()

            max_error = max(max_error, error)

        if max_error >= 1e-4:
            raise AssertionError(
                f"Frequency response validation failed: {max_error}"
            )

        if not torch.isfinite(response).all():
            raise AssertionError("Non-finite frequency response detected.")

        return max_error

    # =============================================
    # Calculate beamforming
    # =============================================

    def calculate_beamforming(self, response):

        # Matched-filter convention:
        #
        # y = w^H h
        #
        # Codebook vectors are conjugated.

        beam_response = torch.einsum(
            "ba,akt->bkt",
            torch.conj(self.codebook),
            response
        )

        beam_power = torch.abs(beam_response) ** 2

        optimal_beams = torch.argmax(
            beam_power,
            dim=0
        )

        optimal_power = torch.max(
            beam_power,
            dim=0
        ).values

        return beam_power, optimal_beams, optimal_power

    # =============================================
    # Evaluate common wideband beam
    # =============================================

    def evaluate_common_beam(
        self,
        beam_power,
        optimal_power,
        optimal_beams
    ):

        # One beam selected using average power
        # over all subcarriers and time samples.

        average_beam_power = torch.mean(
            beam_power,
            dim=(1, 2)
        )

        common_beam = torch.argmax(
            average_beam_power
        ).item()

        common_power = beam_power[common_beam]

        optimal_average = torch.mean(
            optimal_power
        ).item()

        common_average = torch.mean(
            common_power
        ).item()

        power_loss_db = 10.0 * np.log10(
            max(optimal_average, 1e-12)
            / max(common_average, 1e-12)
        )

        # Beam disagreement across subcarriers,
        # evaluated independently at each time.

        disagreement = []

        num_subcarriers = optimal_beams.shape[0]

        for time_index in range(self.time_steps):

            selected = optimal_beams[:, time_index]

            counts = torch.bincount(
                selected,
                minlength=self.num_antennas
            )

            dominant_count = torch.max(counts).item()

            disagreement.append(
                1.0 - dominant_count / num_subcarriers
            )

        disagreement = np.asarray(disagreement)

        # Frequency selectivity:
        # normalized standard deviation of spatially
        # averaged channel power across subcarriers.

        channel_power = torch.mean(
            torch.abs(response := self._current_response) ** 2,
            dim=0
        )

        mean_power_per_subcarrier = torch.mean(
            channel_power,
            dim=1
        )

        mean_power = torch.mean(
            mean_power_per_subcarrier
        ).item()

        frequency_selectivity = (
            torch.std(
                mean_power_per_subcarrier,
                unbiased=False
            ).item()
            / max(mean_power, 1e-12)
        )

        unique_beams = torch.unique(optimal_beams).numel()

        beam_counts = torch.bincount(
            optimal_beams.flatten(),
            minlength=self.codebook.shape[0]
        )

        dominant_probability = (
            torch.max(beam_counts).item()
            / optimal_beams.numel()
        )

        entropy_probabilities = (
            beam_counts[beam_counts > 0].float()
            / optimal_beams.numel()
        )

        beam_entropy = (
            -torch.sum(
                entropy_probabilities
                * torch.log2(entropy_probabilities)
            ).item()
        )

        return {
            "common_beam": int(common_beam),
            "unique_beams": int(unique_beams),
            "dominant_beam_probability": float(dominant_probability),
            "beam_entropy_bits": float(beam_entropy),
            "frequency_selectivity": float(frequency_selectivity),
            "beam_disagreement": float(np.mean(disagreement)),
            "common_beam_power_loss_db": float(power_loss_db),
            "optimal_average_power": float(optimal_average),
            "common_average_power": float(common_average)
        }

    # =============================================
    # Analyze one bandwidth
    # =============================================

    def analyze_bandwidth(
        self,
        h,
        tau,
        batch_index,
        bandwidth_mhz
    ):

        frequencies = self.generate_subcarrier_frequencies(
            bandwidth_mhz
        )

        response = self.calculate_frequency_response(
            h,
            tau,
            batch_index,
            frequencies
        )

        validation_error = self.validate_frequency_response(
            h,
            tau,
            response,
            frequencies,
            batch_index
        )

        # Make response available to metric calculation.
        self._current_response = response

        beam_power, optimal_beams, optimal_power = (
            self.calculate_beamforming(response)
        )

        metrics = self.evaluate_common_beam(
            beam_power,
            optimal_power,
            optimal_beams
        )

        metrics["validation_error"] = float(validation_error)

        return metrics

    # =============================================
    # Confidence intervals
    # =============================================

    def confidence_interval(self, values):

        values = np.asarray(values, dtype=float)

        mean = float(np.mean(values))

        std = float(np.std(values, ddof=1))

        sem = std / np.sqrt(len(values))

        # Approximate 95% Student-t interval for n=30.
        # t(0.975, 29) ≈ 2.045.

        margin = 2.045 * sem

        return {
            "mean": mean,
            "std": std,
            "ci95_lower": float(mean - margin),
            "ci95_upper": float(mean + margin)
        }

    # =============================================
    # Run experiment
    # =============================================

    def run(self):

        h, tau = self.generate_channel()

        raw_results = {}

        summary = {}

        metric_names = [
            "frequency_selectivity",
            "beam_disagreement",
            "common_beam_power_loss_db",
            "unique_beams",
            "dominant_beam_probability",
            "beam_entropy_bits"
        ]

        for bandwidth in self.bandwidths_mhz:

            print("\n" + "=" * 65)

            print(f"Analyzing bandwidth: {bandwidth} MHz")

            print("=" * 65)

            trial_results = []

            for realization in range(self.num_realizations):

                metrics = self.analyze_bandwidth(
                    h,
                    tau,
                    realization,
                    bandwidth
                )

                trial_results.append(metrics)

                if (realization + 1) % 10 == 0:
                    print(
                        f"Completed {realization + 1}/"
                        f"{self.num_realizations} realizations"
                    )

            raw_results[str(bandwidth)] = trial_results

            bandwidth_summary = {}

            for metric in metric_names:

                values = [
                    result[metric]
                    for result in trial_results
                ]

                bandwidth_summary[metric] = (
                    self.confidence_interval(values)
                )

            summary[str(bandwidth)] = bandwidth_summary

        self.save_results(raw_results, summary)

        self.print_summary(summary)

        self.plot_results(summary)

        print("\nEXPERIMENT 004C.6 COMPLETED")

        return raw_results, summary

    # =============================================
    # Save results
    # =============================================

    def save_results(self, raw_results, summary):

        raw_path = self.output_dir / "fixed_numerology_results.json"

        summary_path = self.output_dir / "fixed_numerology_summary.json"

        metadata = {
            "experiment": "004C.6",
            "seed": self.seed,
            "num_realizations": self.num_realizations,
            "subcarrier_spacing_hz": self.subcarrier_spacing,
            "bandwidths_mhz": self.bandwidths_mhz,
            "configurations": self.configurations,
            "channel_model": "3GPP CDL-A",
            "carrier_frequency_hz": self.simulator.carrier_frequency,
            "speed_mps": self.simulator.speed,
            "delay_spread_s": 100e-9,
            "paired_realizations": True
        }

        with open(raw_path, "w") as f:

            json.dump(
                {
                    "metadata": metadata,
                    "results": raw_results
                },
                f,
                indent=4
            )

        with open(summary_path, "w") as f:

            json.dump(
                {
                    "metadata": metadata,
                    "summary": summary
                },
                f,
                indent=4
            )

        print("\nSaved:", raw_path)
        print("Saved:", summary_path)

    # =============================================
    # Print summary
    # =============================================

    def print_summary(self, summary):

        print("\nBANDWIDTH COMPARISON")

        print("=" * 110)

        print(
            f"{'Bandwidth':<12}"
            f"{'Selectivity':<18}"
            f"{'Disagreement':<18}"
            f"{'Power Loss (dB)':<20}"
            f"{'Unique Beams':<15}"
        )

        print("-" * 110)

        for bandwidth in self.bandwidths_mhz:

            result = summary[str(bandwidth)]

            selectivity = result["frequency_selectivity"]["mean"]

            disagreement = result["beam_disagreement"]["mean"]

            power_loss = result["common_beam_power_loss_db"]["mean"]

            unique = result["unique_beams"]["mean"]

            print(
                f"{bandwidth:<12}"
                f"{selectivity:<18.5f}"
                f"{disagreement:<18.5f}"
                f"{power_loss:<20.5f}"
                f"{unique:<15.2f}"
            )

        print("=" * 110)

    # =============================================
    # Plot results
    # =============================================

    def plot_results(self, summary):

        bandwidths = self.bandwidths_mhz

        metrics = [
            (
                "frequency_selectivity",
                "Frequency Selectivity",
                "fixed_numerology_selectivity.png"
            ),
            (
                "beam_disagreement",
                "Mean Beam Disagreement",
                "fixed_numerology_disagreement.png"
            ),
            (
                "common_beam_power_loss_db",
                "Common-Beam Power Loss (dB)",
                "fixed_numerology_power_loss.png"
            )
        ]

        for metric, label, filename in metrics:

            means = []
            lower_errors = []
            upper_errors = []

            for bandwidth in bandwidths:

                result = summary[str(bandwidth)][metric]

                mean = result["mean"]

                means.append(mean)

                lower_errors.append(
                    mean - result["ci95_lower"]
                )

                upper_errors.append(
                    result["ci95_upper"] - mean
                )

            plt.figure(figsize=(9, 6))

            plt.errorbar(
                bandwidths,
                means,
                yerr=[lower_errors, upper_errors],
                marker="o",
                capsize=5
            )

            plt.xlabel("Occupied Bandwidth (MHz)")
            plt.ylabel(label)

            plt.title(
                f"{label} vs Occupied Bandwidth"
            )

            plt.grid(True, alpha=0.3)

            plt.tight_layout()

            path = self.output_dir / filename

            plt.savefig(path, dpi=300)

            plt.close()

            print("Generated:", path)

        # Combined comparison plot.

        plt.figure(figsize=(10, 6))

        for metric, label, _ in metrics:

            means = [
                summary[str(bandwidth)][metric]["mean"]
                for bandwidth in bandwidths
            ]

            plt.plot(
                bandwidths,
                means,
                marker="o",
                label=label
            )

        plt.xlabel("Occupied Bandwidth (MHz)")
        plt.ylabel("Metric Value")

        plt.title(
            "Fixed-Numerology Bandwidth Comparison"
        )

        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()

        path = (
            self.output_dir
            / "fixed_numerology_bandwidth_comparison.png"
        )

        plt.savefig(path, dpi=300)

        plt.close()

        print("Generated:", path)


# =============================================
# Entry point
# =============================================

if __name__ == "__main__":

    experiment = FixedNumerologyExperiment()

    experiment.run()