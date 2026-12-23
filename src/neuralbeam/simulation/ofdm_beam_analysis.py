import numpy as np
import torch
import matplotlib.pyplot as plt

from pathlib import Path

from neuralbeam.simulation.ofdm_beamforming import (
    OFDMBeamformingSimulator
)


class OFDMBeamAnalyzer:

    def __init__(self):

        self.simulator = OFDMBeamformingSimulator()

        self.output_dir = Path("results")
        self.output_dir.mkdir(exist_ok=True)

    # ============================================
    # Frequency correlation
    # ============================================

    def calculate_frequency_correlation(self, H):

        """
        Calculate normalized frequency correlation.

        H shape:
            [antennas, subcarriers, time]

        Correlation is calculated across antennas
        and time samples for each subcarrier lag.
        """

        H = H.detach().cpu().numpy()

        num_subcarriers = H.shape[1]

        correlations = []

        for lag in range(num_subcarriers):

            first = H[:, :num_subcarriers-lag, :]
            second = H[:, lag:, :]

            numerator = np.sum(
                first * np.conj(second)
            )

            denominator = np.sqrt(
                np.sum(np.abs(first) ** 2)
                *
                np.sum(np.abs(second) ** 2)
            )

            correlation = (
                np.abs(numerator)
                / max(denominator, 1e-12)
            )

            correlations.append(float(correlation))

        return np.asarray(correlations)

    # ============================================
    # Frequency selectivity
    # ============================================

    def calculate_frequency_selectivity(self, H):

        """
        Measure variation of channel power across
        subcarriers for each antenna/time pair.

        Returns normalized standard deviation.
        """

        power = torch.abs(H) ** 2

        mean_power = torch.mean(
            power,
            dim=1
        )

        std_power = torch.std(
            power,
            dim=1,
            unbiased=False
        )

        selectivity = (
            std_power
            / torch.clamp(mean_power, min=1e-12)
        )

        return {
            "mean_frequency_selectivity": float(
                torch.mean(selectivity).item()
            ),
            "median_frequency_selectivity": float(
                torch.median(selectivity).item()
            ),
            "maximum_frequency_selectivity": float(
                torch.max(selectivity).item()
            )
        }

    # ============================================
    # Beam occupancy and entropy
    # ============================================

    def calculate_beam_statistics(self, optimal_beams):

        beams = optimal_beams.detach().cpu().numpy()

        flattened = beams.flatten()

        counts = np.bincount(
            flattened,
            minlength=self.simulator.num_tx_antennas
        )

        probabilities = (
            counts / max(len(flattened), 1)
        )

        nonzero = probabilities > 0

        entropy = -np.sum(
            probabilities[nonzero]
            * np.log2(probabilities[nonzero])
        )

        return {
            "beam_counts": counts,
            "beam_probabilities": probabilities,
            "beam_entropy_bits": float(entropy),
            "unique_beams": int(np.count_nonzero(counts)),
            "dominant_beam": int(np.argmax(counts)),
            "dominant_beam_probability": float(
                np.max(probabilities)
            )
        }

    # ============================================
    # Per-subcarrier common-beam penalty
    # ============================================

    def calculate_subcarrier_loss(
        self,
        optimal_power,
        common_power
    ):

        oracle = torch.mean(
            optimal_power,
            dim=1
        )

        common = torch.mean(
            common_power,
            dim=1
        )

        oracle_np = oracle.detach().cpu().numpy()
        common_np = common.detach().cpu().numpy()

        loss_db = 10.0 * np.log10(
            np.maximum(oracle_np, 1e-12)
            /
            np.maximum(common_np, 1e-12)
        )

        return {
            "per_subcarrier_oracle_power": oracle_np,
            "per_subcarrier_common_power": common_np,
            "subcarrier_loss_db": loss_db,
            "mean_loss_db": float(np.mean(loss_db)),
            "median_loss_db": float(np.median(loss_db)),
            "p95_loss_db": float(np.percentile(loss_db, 95)),
            "maximum_loss_db": float(np.max(loss_db)),
            "minimum_loss_db": float(np.min(loss_db))
        }

    # ============================================
    # Visualization
    # ============================================

    def generate_visualizations(
        self,
        frequency_correlation,
        beam_statistics,
        subcarrier_loss
    ):

        print("\nGenerating analysis visualizations...")

        # ----------------------------------------
        # Frequency correlation
        # ----------------------------------------

        plt.figure(figsize=(10, 5))

        plt.plot(
            np.arange(len(frequency_correlation)),
            frequency_correlation
        )

        plt.xlabel("Subcarrier Lag")
        plt.ylabel("Normalized Correlation")

        plt.title("CDL-A Frequency Correlation")

        plt.grid(True)

        plt.tight_layout()

        plt.savefig(
            self.output_dir / "ofdm_frequency_correlation.png",
            dpi=300
        )

        plt.close()

        # ----------------------------------------
        # Beam occupancy
        # ----------------------------------------

        counts = beam_statistics["beam_counts"]

        active = np.where(counts > 0)[0]

        plt.figure(figsize=(10, 5))

        plt.bar(
            active,
            counts[active]
        )

        plt.xlabel("Beam Index")
        plt.ylabel("Selection Count")

        plt.title("Optimal Beam Occupancy")

        plt.grid(axis="y")

        plt.tight_layout()

        plt.savefig(
            self.output_dir / "ofdm_beam_occupancy.png",
            dpi=300
        )

        plt.close()

        # ----------------------------------------
        # Subcarrier power loss
        # ----------------------------------------

        loss = subcarrier_loss["subcarrier_loss_db"]

        plt.figure(figsize=(11, 5))

        plt.plot(
            np.arange(len(loss)),
            loss
        )

        plt.axhline(
            np.mean(loss),
            linestyle="--",
            label="Mean loss"
        )

        plt.xlabel("Subcarrier Index")
        plt.ylabel("Power Loss (dB)")

        plt.title("Common-Beam Power Penalty")

        plt.legend()
        plt.grid(True)

        plt.tight_layout()

        plt.savefig(
            self.output_dir / "ofdm_subcarrier_loss.png",
            dpi=300
        )

        plt.close()

        # ----------------------------------------
        # Loss distribution
        # ----------------------------------------

        plt.figure(figsize=(9, 5))

        plt.hist(
            loss,
            bins=30
        )

        plt.xlabel("Power Loss (dB)")
        plt.ylabel("Subcarrier Count")

        plt.title("Distribution of Common-Beam Power Loss")

        plt.grid(axis="y")

        plt.tight_layout()

        plt.savefig(
            self.output_dir / "ofdm_loss_distribution.png",
            dpi=300
        )

        plt.close()

    # ============================================
    # Main execution
    # ============================================

    def run(self):

        print("\nNEURALBEAM 6G")

        print("=" * 60)

        print(
            "Experiment 004C.3: Frequency and Beam Analysis"
        )

        print("=" * 60)

        # Generate channel

        h, tau = self.simulator.generate_channel()

        # Calculate frequency response

        H = self.simulator.calculate_frequency_response(
            h,
            tau
        )

        # Validate frequency response

        self.simulator.validate_frequency_response(
            h,
            tau,
            H
        )

        # Calculate beamforming

        beam_power, optimal_beams, optimal_power = (
            self.simulator.calculate_beamforming(H)
        )

        (
            common_beam,
            average_beam_power,
            common_power
        ) = self.simulator.calculate_wideband_beamforming(
            beam_power
        )

        # Frequency analysis

        frequency_correlation = (
            self.calculate_frequency_correlation(H)
        )

        frequency_selectivity = (
            self.calculate_frequency_selectivity(H)
        )

        # Beam statistics

        beam_statistics = self.calculate_beam_statistics(
            optimal_beams
        )

        # Common-beam penalty

        subcarrier_loss = self.calculate_subcarrier_loss(
            optimal_power,
            common_power
        )

        # ----------------------------------------
        # Results
        # ----------------------------------------

        print("\nFREQUENCY SELECTIVITY")

        print("-" * 60)

        for key, value in frequency_selectivity.items():
            print(f"{key}: {value}")

        print("\nFREQUENCY CORRELATION")

        print("-" * 60)

        print(
            "Zero-lag correlation:",
            frequency_correlation[0]
        )

        print(
            "Adjacent-subcarrier correlation:",
            frequency_correlation[1]
        )

        print(
            "Correlation at lag 10:",
            frequency_correlation[10]
        )

        print(
            "Correlation at lag 50:",
            frequency_correlation[50]
        )

        print("\nBEAM STATISTICS")

        print("-" * 60)

        print(
            "Unique beams:",
            beam_statistics["unique_beams"]
        )

        print(
            "Dominant beam:",
            beam_statistics["dominant_beam"]
        )

        print(
            "Dominant beam probability:",
            beam_statistics["dominant_beam_probability"]
        )

        print(
            "Beam entropy (bits):",
            beam_statistics["beam_entropy_bits"]
        )

        print("\nCOMMON-BEAM POWER PENALTY")

        print("-" * 60)

        print(
            "Common beam:",
            common_beam
        )

        print(
            "Mean subcarrier loss (dB):",
            subcarrier_loss["mean_loss_db"]
        )

        print(
            "Median subcarrier loss (dB):",
            subcarrier_loss["median_loss_db"]
        )

        print(
            "95th percentile loss (dB):",
            subcarrier_loss["p95_loss_db"]
        )

        print(
            "Maximum subcarrier loss (dB):",
            subcarrier_loss["maximum_loss_db"]
        )

        print(
            "Minimum subcarrier loss (dB):",
            subcarrier_loss["minimum_loss_db"]
        )

        # Visualizations

        self.generate_visualizations(
            frequency_correlation,
            beam_statistics,
            subcarrier_loss
        )

        print("\nEXPERIMENT 004C.3 COMPLETED")

        return {
            "frequency_correlation": frequency_correlation,
            "frequency_selectivity": frequency_selectivity,
            "beam_statistics": beam_statistics,
            "subcarrier_loss": subcarrier_loss
        }


if __name__ == "__main__":

    analyzer = OFDMBeamAnalyzer()

    analyzer.run()