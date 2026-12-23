import json
import numpy as np
import torch
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.stats import t

from neuralbeam.simulation.ofdm_beamforming import (
    OFDMBeamformingSimulator
)


class OFDMStatisticalValidator:

    def __init__(self):

        self.simulator = OFDMBeamformingSimulator()

        self.output_dir = Path("results")
        self.output_dir.mkdir(exist_ok=True)

        self.num_realizations = 30

        self.bandwidth_configs = {
            "3 MHz": 15e3,
            "6 MHz": 30e3,
            "12 MHz": 60e3,
            "24 MHz": 120e3
        }

        # Reduce memory consumption.
        self.simulator.channel_simulator.batch_size = 1

    # ============================================
    # Configure bandwidth
    # ============================================

    def configure_bandwidth(self, spacing):

        sim = self.simulator

        sim.subcarrier_spacing = spacing

        negative = np.arange(-100, 0)
        positive = np.arange(1, 101)

        indices = np.concatenate([
            negative,
            positive
        ])

        sim.subcarrier_indices = indices

        sim.subcarrier_frequencies = (
            indices * spacing
        )

    # ============================================
    # Analyze one channel realization
    # ============================================

    def analyze_realization(self, h, tau, spacing):

        self.configure_bandwidth(spacing)

        sim = self.simulator

        H = sim.calculate_frequency_response(h, tau)

        if not torch.isfinite(H).all():
            raise RuntimeError(
                "Non-finite frequency response detected."
            )

        beam_power, optimal_beams, optimal_power = (
            sim.calculate_beamforming(H)
        )

        (
            common_beam,
            average_beam_power,
            common_power
        ) = sim.calculate_wideband_beamforming(
            beam_power
        )

        performance = sim.evaluate_wideband_performance(
            optimal_power,
            common_power
        )

        disagreement = sim.calculate_beam_disagreement(
            optimal_beams
        )

        # Frequency-selectivity coefficient of variation.

        channel_power = torch.abs(H) ** 2

        mean_power = torch.mean(
            channel_power,
            dim=1
        )

        std_power = torch.std(
            channel_power,
            dim=1,
            unbiased=False
        )

        selectivity = (
            std_power /
            torch.clamp(mean_power, min=1e-12)
        )

        return {

            "frequency_selectivity": float(
                torch.mean(selectivity).item()
            ),

            "beam_disagreement": float(
                np.mean(disagreement)
            ),

            "maximum_beam_disagreement": float(
                np.max(disagreement)
            ),

            "power_loss_db": float(
                performance["wideband_power_loss_db"]
            ),

            "power_loss_percent": float(
                performance["wideband_power_loss_percent"]
            ),

            "common_beam": int(common_beam),

            "unique_beams": int(
                torch.unique(optimal_beams).numel()
            )
        }

    # ============================================
    # Confidence intervals
    # ============================================

    @staticmethod
    def calculate_statistics(values):

        values = np.asarray(values, dtype=float)

        n = len(values)

        if n < 2:
            raise ValueError(
                "At least two realizations are required."
            )

        mean = np.mean(values)

        std = np.std(values, ddof=1)

        standard_error = (
            std / np.sqrt(n)
        )

        critical_value = t.ppf(
            0.975,
            df=n - 1
        )

        margin = (
            critical_value * standard_error
        )

        return {

            "sample_count": int(n),

            "mean": float(mean),

            "std": float(std),

            "standard_error": float(
                standard_error
            ),

            "ci_lower": float(
                mean - margin
            ),

            "ci_upper": float(
                mean + margin
            )
        }

    # ============================================
    # Run experiment
    # ============================================

    def run(self):

        print("\nNEURALBEAM 6G")

        print("=" * 65)

        print(
            "Experiment 004C.5: Multi-Realization Validation"
        )

        print("=" * 65)

        all_results = []

        # Generate independent channel realizations.
        # Each realization is reused across all bandwidths.

        for realization in range(self.num_realizations):

            seed = 1000 + realization

            print(
                f"\nRealization {realization + 1}/"
                f"{self.num_realizations}"
            )

            torch.manual_seed(seed)
            np.random.seed(seed)

            h, tau = (
                self.simulator.channel_simulator.simulate()
            )

            for label, spacing in (
                self.bandwidth_configs.items()
            ):

                metrics = self.analyze_realization(
                    h,
                    tau,
                    spacing
                )

                record = {

                    "realization": realization + 1,

                    "seed": seed,

                    "bandwidth": label,

                    "bandwidth_mhz": (
                        200 * spacing / 1e6
                    ),

                    **metrics
                }

                all_results.append(record)

                print(
                    f"{label}: "
                    f"selectivity="
                    f"{metrics['frequency_selectivity']:.4f}, "
                    f"disagreement="
                    f"{metrics['beam_disagreement']:.4f}, "
                    f"power_loss="
                    f"{metrics['power_loss_db']:.4f} dB"
                )

        # ========================================
        # Aggregate results
        # ========================================

        metrics_to_analyze = [

            "frequency_selectivity",

            "beam_disagreement",

            "power_loss_db"

        ]

        summary = {}

        for label in self.bandwidth_configs:

            summary[label] = {}

            subset = [
                r for r in all_results
                if r["bandwidth"] == label
            ]

            for metric in metrics_to_analyze:

                values = [
                    r[metric] for r in subset
                ]

                summary[label][metric] = (
                    self.calculate_statistics(values)
                )

        # ========================================
        # Print summary
        # ========================================

        print("\nSTATISTICAL SUMMARY")

        print("=" * 90)

        for label, metrics in summary.items():

            print(f"\n{label}")

            for metric, stats in metrics.items():

                print(
                    f"{metric}: "
                    f"mean={stats['mean']:.5f}, "
                    f"std={stats['std']:.5f}, "
                    f"95% CI="
                    f"[{stats['ci_lower']:.5f}, "
                    f"{stats['ci_upper']:.5f}]"
                )

        # ========================================
        # Save results
        # ========================================

        with open(
            self.output_dir / "ofdm_realization_results.json",
            "w"
        ) as file:

            json.dump(
                all_results,
                file,
                indent=4
            )

        with open(
            self.output_dir / "ofdm_statistical_summary.json",
            "w"
        ) as file:

            json.dump(
                summary,
                file,
                indent=4
            )

        self.plot_results(summary)

        print("\nGenerated:")

        print("results/ofdm_realization_results.json")

        print("results/ofdm_statistical_summary.json")

        print("results/ofdm_statistical_validation.png")

        print("results/ofdm_beam_disagreement_confidence.png")

        print("results/ofdm_power_loss_db_confidence.png")

        print("\nEXPERIMENT 004C.5 COMPLETED")

        return all_results, summary

    # ============================================
    # Plot statistical results
    # ============================================

    def plot_results(self, summary):

        metrics = [

            (
                "frequency_selectivity",
                "Frequency Selectivity",
                "ofdm_statistical_validation.png"
            ),

            (
                "beam_disagreement",
                "Beam Disagreement",
                "ofdm_beam_disagreement_confidence.png"
            ),

            (
                "power_loss_db",
                "Common-Beam Power Loss (dB)",
                "ofdm_power_loss_db_confidence.png"
            )

        ]

        bandwidths = [3, 6, 12, 24]

        for metric, ylabel, filename in metrics:

            means = []
            lower = []
            upper = []

            for label in self.bandwidth_configs:

                stats = summary[label][metric]

                means.append(stats["mean"])

                lower.append(
                    stats["mean"] - stats["ci_lower"]
                )

                upper.append(
                    stats["ci_upper"] - stats["mean"]
                )

            plt.figure(figsize=(9, 5))

            plt.errorbar(
                bandwidths,
                means,
                yerr=[lower, upper],
                marker="o",
                capsize=5
            )

            plt.xlabel("Occupied Bandwidth (MHz)")

            plt.ylabel(ylabel)

            plt.title(
                f"{ylabel} Across Channel Realizations"
            )

            plt.grid(True)

            plt.tight_layout()

            plt.savefig(
                self.output_dir / filename,
                dpi=300
            )

            plt.close()

            print(
                f"Saved: results/{filename}"
            )


if __name__ == "__main__":

    validator = OFDMStatisticalValidator()

    validator.run()