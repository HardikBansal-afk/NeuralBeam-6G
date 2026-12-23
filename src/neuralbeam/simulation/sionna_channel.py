import torch
import numpy as np
import matplotlib.pyplot as plt

from sionna.phy.channel import (
    RayleighBlockFading,
    AWGN
)


class SionnaChannelSimulator:

    def __init__(
        self,
        batch_size=10000,
        time_steps=100,
        snr_db=20
    ):

        self.batch_size = batch_size
        self.time_steps = time_steps
        self.snr_db = snr_db

        self.device = "cpu"

        self.channel_model = RayleighBlockFading(
            num_rx=1,
            num_rx_ant=1,
            num_tx=1,
            num_tx_ant=1,
            device=self.device
        )

        self.noise_model = AWGN(
            device=self.device
        )

    def simulate(self):

        # Generate Rayleigh channel coefficients

        h, tau = self.channel_model(
            batch_size=self.batch_size,
            num_time_steps=self.time_steps,
            sampling_frequency=1e6
        )

        h = h.reshape(
            self.batch_size,
            self.time_steps
        )

        # Generate transmitted complex symbols

        x = torch.ones(
            self.batch_size,
            self.time_steps,
            dtype=torch.complex64
        )

        # Apply fading

        faded_signal = h * x

        # Convert SNR to noise variance

        noise_variance = 10 ** (-self.snr_db / 10)

        # Apply AWGN

        received_signal = self.noise_model(
            faded_signal,
            noise_variance
        )

        return h, faded_signal, received_signal

    def evaluate(self, h, faded, received):

        signal_power = torch.mean(
            torch.abs(faded) ** 2
        )

        received_power = torch.mean(
            torch.abs(received) ** 2
        )

        noise_power = torch.mean(
            torch.abs(received - faded) ** 2
        )

        empirical_snr = 10 * torch.log10(
            signal_power / noise_power
        )

        return {
            "channel_power": signal_power.item(),
            "received_power": received_power.item(),
            "noise_power": noise_power.item(),
            "empirical_snr_db": empirical_snr.item()
        }


if __name__ == "__main__":

    simulator = SionnaChannelSimulator()

    h, faded, received = simulator.simulate()

    metrics = simulator.evaluate(
        h,
        faded,
        received
    )

    print("\nNEURALBEAM 6G")
    print("=" * 45)

    print("Experiment 002: Sionna Rayleigh Channel")

    for key, value in metrics.items():

        print(f"{key}: {value:.6f}")

    # Visualize channel fading

    channel_power = torch.abs(h[0]).numpy() ** 2

    plt.figure(figsize=(12, 5))

    plt.plot(channel_power)

    plt.xlabel("Time step")
    plt.ylabel("Channel power")

    plt.title(
        "NeuralBeam 6G - Rayleigh Channel Fading"
    )

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        "results/rayleigh_fading.png",
        dpi=150
    )

    plt.show()