import torch
import numpy as np
import matplotlib.pyplot as plt

from sionna.phy.channel.tr38901 import (
    CDL,
    Antenna,
    AntennaArray
)


class CDLMIMOSimulator:

    def __init__(self):

        self.batch_size = 128
        self.time_steps = 200

        self.carrier_frequency = 3.5e9
        self.sampling_frequency = 10e3

        self.num_tx_antennas = 64
        self.num_rx_antennas = 1

        self.speed = 30.0

        self.device = "cpu"

        # ---------------------------------
        # Base Station Antenna Array
        # ---------------------------------

        self.bs_array = AntennaArray(
            num_rows=1,
            num_cols=self.num_tx_antennas,
            polarization="single",
            polarization_type="V",
            antenna_pattern="38.901",
            carrier_frequency=self.carrier_frequency,
            horizontal_spacing=0.5,
            device=self.device
        )

        # ---------------------------------
        # User Equipment Antenna
        # ---------------------------------

        self.ut_array = Antenna(
            polarization="single",
            polarization_type="V",
            antenna_pattern="38.901",
            carrier_frequency=self.carrier_frequency,
            device=self.device
        )

        # ---------------------------------
        # CDL Channel
        # ---------------------------------

        self.channel = CDL(
            model="A",
            delay_spread=100e-9,
            carrier_frequency=self.carrier_frequency,
            ut_array=self.ut_array,
            bs_array=self.bs_array,
            direction="downlink",
            min_speed=self.speed,
            max_speed=self.speed,
            device=self.device
        )

        # ---------------------------------
        # Beam Codebook
        # ---------------------------------

        self.num_beams = 64

        self.direction_cosines = np.linspace(
            -0.95,
            0.95,
            self.num_beams
        )

        self.beam_angles = np.degrees(
            np.arcsin(self.direction_cosines)
        )

        self.beam_codebook = self.generate_codebook()

    def generate_codebook(self):

        n = np.arange(self.num_tx_antennas)

        codebook = []

        for angle in self.beam_angles:

            u = np.sin(np.radians(angle))

            steering = np.exp(
                -1j * np.pi * n * u
            ) / np.sqrt(self.num_tx_antennas)

            codebook.append(steering)

        return np.asarray(codebook)

    def simulate(self):

        h, tau = self.channel(
            batch_size=self.batch_size,
            num_time_steps=self.time_steps,
            sampling_frequency=self.sampling_frequency
        )

        return h, tau

    def calculate_beam_power(self, h):

        # First batch, receiver, receiver antenna,
        # transmitter and transmitter antenna.

        # Expected shape:
        # [64, num_paths, time_steps]

        channel = h[0, 0, 0, 0, :, :, :]

        # Coherent narrowband aggregation of paths.
        # This is an exploratory carrier-frequency
        # response, not a full OFDM frequency response.

        channel_matrix = torch.sum(
            channel,
            dim=1
        )

        # Shape: [64, 200]

        channel_matrix = channel_matrix.detach().cpu().numpy()

        # Evaluate every candidate beam.

        beam_responses = (
            self.beam_codebook.conj() @ channel_matrix
        )

        # Shape: [64 beams, 200 time samples]

        beam_power = np.abs(beam_responses) ** 2

        return beam_power

    def evaluate(self, beam_power):

        optimal_beams = np.argmax(
            beam_power,
            axis=0
        )

        optimal_power = np.max(
            beam_power,
            axis=0
        )

        beam_switches = np.sum(
            np.diff(optimal_beams) != 0
        )

        return {
            "average_optimal_power": float(
                np.mean(optimal_power)
            ),
            "minimum_optimal_power": float(
                np.min(optimal_power)
            ),
            "maximum_optimal_power": float(
                np.max(optimal_power)
            ),
            "power_variance": float(
                np.var(optimal_power)
            ),
            "beam_switches": int(beam_switches),
            "average_beam_index": float(
                np.mean(optimal_beams)
            )
        }, optimal_beams, optimal_power


if __name__ == "__main__":

    simulator = CDLMIMOSimulator()

    print("\nNEURALBEAM 6G")
    print("=" * 50)

    print("Experiment 004: CDL-A Spatial Beamforming")

    print("\nGenerating channel...")

    h, tau = simulator.simulate()

    print("Channel shape:", tuple(h.shape))
    print("Delay shape:", tuple(tau.shape))

    print("\nCalculating beam responses...")

    beam_power = simulator.calculate_beam_power(h)

    metrics, optimal_beams, optimal_power = (
        simulator.evaluate(beam_power)
    )

    print("\nBEAMFORMING PERFORMANCE")
    print("=" * 50)

    for key, value in metrics.items():

        print(f"{key}: {value}")

    # ---------------------------------
    # Visualization 1: Beam Selection
    # ---------------------------------

    time_axis = (
        np.arange(simulator.time_steps)
        / simulator.sampling_frequency
    ) * 1000

    plt.figure(figsize=(13, 6))

    plt.plot(
        time_axis,
        simulator.beam_angles[optimal_beams]
    )

    plt.xlabel("Time (ms)")
    plt.ylabel("Selected beam angle (degrees)")

    plt.title(
        "NeuralBeam 6G - Optimal Beam Selection"
    )

    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        "results/cdl_optimal_beams.png",
        dpi=150
    )

    plt.show()

    # ---------------------------------
    # Visualization 2: Beam Power
    # ---------------------------------

    plt.figure(figsize=(13, 6))

    plt.plot(
        time_axis,
        optimal_power
    )

    plt.xlabel("Time (ms)")
    plt.ylabel("Optimal beam power")

    plt.title(
        "NeuralBeam 6G - Optimal Beam Power"
    )

    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        "results/cdl_beam_power.png",
        dpi=150
    )

    plt.show()

    # ---------------------------------
    # Visualization 3: Beam Codebook
    # ---------------------------------

    plt.figure(figsize=(13, 6))

    plt.imshow(
        10 * np.log10(
            beam_power + 1e-12
        ),
        aspect="auto",
        origin="lower",
        extent=[
            time_axis[0],
            time_axis[-1],
            0,
            simulator.num_beams
        ]
    )

    plt.colorbar(label="Beam power (dB)")

    plt.xlabel("Time (ms)")
    plt.ylabel("Beam index")

    plt.title(
        "NeuralBeam 6G - Beam Power Heatmap"
    )

    plt.tight_layout()

    plt.savefig(
        "results/cdl_beam_heatmap.png",
        dpi=150
    )

    plt.show()