import numpy as np
import torch
import matplotlib.pyplot as plt

from pathlib import Path

from neuralbeam.simulation.ofdm_beamforming import (
    OFDMBeamformingSimulator
)


class OFDMBandwidthAnalyzer:

    def __init__(self):

        self.simulator = OFDMBeamformingSimulator()

        self.output_dir = Path("results")
        self.output_dir.mkdir(exist_ok=True)

        self.bandwidth_configs = {
            "3 MHz": 15e3,
            "6 MHz": 30e3,
            "12 MHz": 60e3,
            "24 MHz": 120e3
        }

    # ============================================
    # Configure subcarrier frequencies
    # ============================================

    def configure_bandwidth(self, spacing):

        self.simulator.subcarrier_spacing = spacing

        negative_bins = np.arange(-100, 0)
        positive_bins = np.arange(1, 101)

        indices = np.concatenate([
            negative_bins,
            positive_bins
        ])

        self.simulator.subcarrier_indices = indices

        self.simulator.subcarrier_frequencies = (
            indices * spacing
        )

        assert len(
            self.simulator.subcarrier_frequencies
        ) == 200

    # ============================================
    # Analyze one bandwidth configuration
    # ============================================

    def analyze_configuration(self, h, tau, label, spacing):

        print(f"\nAnalyzing bandwidth: {label}")

        self.configure_bandwidth(spacing)

        # Frequency response from the SAME channel

        H = self.simulator.calculate_frequency_response(
            h,
            tau
        )

        # Numerical validation

        validation_error = (
            self.simulator.validate_frequency_response(
                h,
                tau,
                H
            )
        )

        # Beamforming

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

        # Performance

        performance = (
            self.simulator.evaluate_wideband_performance(
                optimal_power,
                common_power
            )
        )

        # Beam disagreement

        disagreement = (
            self.simulator.calculate_beam_disagreement(
                optimal_beams
            )
        )

        # Frequency selectivity

        power = torch.abs(H) ** 2

        mean_power = torch.mean(power, dim=1)

        std_power = torch.std(
            power,
            dim=1,
            unbiased=False
        )

        selectivity = (
            std_power /
            torch.clamp(mean_power, min=1e-12)
        )

        mean_selectivity = torch.mean(selectivity).item()

        # Unique optimal beams

        unique_beams = torch.unique(optimal_beams).numel()

        # Mean disagreement

        mean_disagreement = float(
            np.mean(disagreement)
        )

        maximum_disagreement = float(
            np.max(disagreement)
        )

        # Results

        result = {

            "bandwidth_mhz": float(
                200 * spacing / 1e6
            ),

            "subcarrier_spacing_khz": float(
                spacing / 1e3
            ),

            "common_beam": int(common_beam),

            "unique_beams": int(unique_beams),

            "mean_frequency_selectivity": float(
                mean_selectivity
            ),

            "mean_beam_disagreement": mean_disagreement,

            "maximum_beam_disagreement": maximum_disagreement,

            "power_loss_percent": performance[
                "wideband_power_loss_percent"
            ],

            "power_loss_db": performance[
                "wideband_power_loss_db"
            ],

            "optimal_average_power": performance[
                "per_subcarrier_average_power"
            ],

            "common_average_power": performance[
                "common_wideband_average_power"
            ],

            "validation_error": float(validation_error)
        }

        return result

    # ============================================
    # Generate comparison plots
    # ============================================

    def generate_plots(self, results):

        bandwidths = [
            r["bandwidth_mhz"] for r in results
        ]

        # ----------------------------------------
        # Power loss vs bandwidth
        # ----------------------------------------

        losses = [
            r["power_loss_db"] for r in results
        ]

        plt.figure(figsize=(9, 5))

        plt.plot(
            bandwidths,
            losses,
            marker="o"
        )

        plt.xlabel("Occupied Bandwidth (MHz)")
        plt.ylabel("Common-Beam Power Loss (dB)")

        plt.title("Bandwidth vs Common-Beam Power Loss")

        plt.grid(True)

        plt.tight_layout()

        plt.savefig(
            self.output_dir / "bandwidth_power_loss.png",
            dpi=300
        )

        plt.close()

        # ----------------------------------------
        # Frequency selectivity
        # ----------------------------------------

        selectivity = [
            r["mean_frequency_selectivity"]
            for r in results
        ]

        plt.figure(figsize=(9, 5))

        plt.plot(
            bandwidths,
            selectivity,
            marker="o"
        )

        plt.xlabel("Occupied Bandwidth (MHz)")
        plt.ylabel("Mean Frequency Selectivity")

        plt.title("Bandwidth vs Frequency Selectivity")

        plt.grid(True)

        plt.tight_layout()

        plt.savefig(
            self.output_dir / "bandwidth_selectivity.png",
            dpi=300
        )

        plt.close()

        # ----------------------------------------
        # Beam disagreement
        # ----------------------------------------

        disagreement = [
            r["mean_beam_disagreement"]
            for r in results
        ]

        plt.figure(figsize=(9, 5))

        plt.plot(
            bandwidths,
            disagreement,
            marker="o"
        )

        plt.xlabel("Occupied Bandwidth (MHz)")
        plt.ylabel("Mean Beam Disagreement")

        plt.title("Bandwidth vs Beam Disagreement")

        plt.grid(True)

        plt.tight_layout()

        plt.savefig(
            self.output_dir / "bandwidth_beam_disagreement.png",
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
            "Experiment 004C.4: Bandwidth Sensitivity Analysis"
        )

        print("=" * 60)

        # Generate channel exactly once

        h, tau = self.simulator.generate_channel()

        results = []

        for label, spacing in self.bandwidth_configs.items():

            result = self.analyze_configuration(
                h,
                tau,
                label,
                spacing
            )

            results.append(result)

        # ----------------------------------------
        # Report
        # ----------------------------------------

        print("\nBANDWIDTH COMPARISON")

        print("=" * 90)

        headers = [
            "Bandwidth",
            "Common Beam",
            "Unique Beams",
            "Selectivity",
            "Disagreement",
            "Power Loss (dB)"
        ]

        print(
            f"{headers[0]:<14}"
            f"{headers[1]:<15}"
            f"{headers[2]:<15}"
            f"{headers[3]:<15}"
            f"{headers[4]:<17}"
            f"{headers[5]:<15}"
        )

        print("-" * 90)

        for r in results:

            print(
                f"{r['bandwidth_mhz']:<14.1f}"
                f"{r['common_beam']:<15}"
                f"{r['unique_beams']:<15}"
                f"{r['mean_frequency_selectivity']:<15.5f}"
                f"{r['mean_beam_disagreement']:<17.5f}"
                f"{r['power_loss_db']:<15.5f}"
            )

        # ----------------------------------------
        # Visualizations
        # ----------------------------------------

        self.generate_plots(results)

        # ----------------------------------------
        # Save numerical results
        # ----------------------------------------

        import json

        with open(
            self.output_dir / "bandwidth_results.json",
            "w"
        ) as file:

            json.dump(
                results,
                file,
                indent=4
            )

        print("\nGenerated files:")

        print("results/bandwidth_power_loss.png")

        print("results/bandwidth_selectivity.png")

        print("results/bandwidth_beam_disagreement.png")

        print("results/bandwidth_results.json")

        print("\nEXPERIMENT 004C.4 COMPLETED")

        return results


if __name__ == "__main__":

    analyzer = OFDMBandwidthAnalyzer()

    analyzer.run()