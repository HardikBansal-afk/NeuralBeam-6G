import torch
import numpy as np
import matplotlib.pyplot as plt

from sionna.phy.channel.tr38901 import TDL


class TDLChannelSimulator:

    def __init__(self):

        self.batch_size = 128
        self.time_steps = 200

        self.carrier_frequency = 3.5e9
        self.sampling_frequency = 10e3

        self.speed = 30.0

        self.channel = TDL(
            model="A",
            delay_spread=100e-9,
            carrier_frequency=self.carrier_frequency,
            min_speed=self.speed,
            max_speed=self.speed,
            device="cpu"
        )

    def simulate(self):

        h, tau = self.channel(
            batch_size=self.batch_size,
            num_time_steps=self.time_steps,
            sampling_frequency=self.sampling_frequency
        )

        return h, tau

    def evaluate(self, h):

        coefficients = h[0, 0, 0, 0, 0]

        channel_power = torch.sum(
            torch.abs(coefficients) ** 2,
            dim=0
        )

        power = channel_power.detach().numpy()

        fading_depth_db = 10 * np.log10(
            np.max(power) / np.min(power)
        )

        return {
            "mean_power": float(np.mean(power)),
            "min_power": float(np.min(power)),
            "max_power": float(np.max(power)),
            "power_variance": float(np.var(power)),
            "fading_depth_db": float(fading_depth_db)
        }, power


if __name__ == "__main__":

    simulator = TDLChannelSimulator()

    h, tau = simulator.simulate()

    metrics, power = simulator.evaluate(h)

    print("\nNEURALBEAM 6G")
    print("=" * 45)

    print("Experiment 003: 3GPP TDL Channel")

    print("Channel shape:", tuple(h.shape))
    print("Delay shape:", tuple(tau.shape))

    print("\nPERFORMANCE METRICS")

    for key, value in metrics.items():
        print(f"{key}: {value:.8f}")

    # --------------------------------
    # Individual Multipath Analysis
    # --------------------------------

    path_power = (
        torch.abs(h[0, 0, 0, 0, 0]) ** 2
    ).detach().numpy()

    time_axis = (
        np.arange(simulator.time_steps)
        / simulator.sampling_frequency
    ) * 1000

    plt.figure(figsize=(13, 6))

    for i in range(min(5, path_power.shape[0])):

        plt.plot(
            time_axis,
            path_power[i],
            label=f"Path {i + 1}"
        )

    plt.xlabel("Time (ms)")
    plt.ylabel("Individual path power")

    plt.title(
        "NeuralBeam 6G - Individual Multipath Evolution"
    )

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        "results/multipath_analysis.png",
        dpi=150
    )

    plt.show()

    # --------------------------------
    # Aggregate Channel Power
    # --------------------------------

    plt.figure(figsize=(13, 5))

    plt.plot(time_axis, power)

    plt.xlabel("Time (ms)")
    plt.ylabel("Aggregate channel power")

    plt.title(
        "NeuralBeam 6G - Aggregate Channel Power"
    )

    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        "results/aggregate_channel_power.png",
        dpi=150
    )

    plt.show()