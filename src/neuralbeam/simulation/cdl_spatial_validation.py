import torch
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from sionna.phy.channel.tr38901 import (
    CDL,
    Antenna,
    AntennaArray
)


class CDLSpatialValidator:

    def __init__(self):

        self.batch_size = 128
        self.time_steps = 200

        self.carrier_frequency = 3.5e9
        self.sampling_frequency = 10e3
        self.speed = 30.0

        self.num_antennas = 64
        self.num_beams = 64

        self.device = "cpu"

        self.output_dir = Path("results")
        self.output_dir.mkdir(exist_ok=True)

        # Base station antenna array

        self.bs_array = AntennaArray(
            num_rows=1,
            num_cols=self.num_antennas,
            polarization="single",
            polarization_type="V",
            antenna_pattern="38.901",
            carrier_frequency=self.carrier_frequency,
            horizontal_spacing=0.5,
            device=self.device
        )

        # User antenna

        self.ut_array = Antenna(
            polarization="single",
            polarization_type="V",
            antenna_pattern="38.901",
            carrier_frequency=self.carrier_frequency,
            device=self.device
        )

        # CDL channel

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

        # Beam codebook consistent with 004A

        self.u = np.linspace(
            -0.95,
            0.95,
            self.num_beams
        )

        self.beam_angles = np.degrees(
            np.arcsin(self.u)
        )

        n = np.arange(self.num_antennas)

        self.codebook = np.exp(
            -2j * np.pi * 0.5
            * self.u[:, None]
            * n[None, :]
        ) / np.sqrt(self.num_antennas)

    # ---------------------------------
    # Generate channel
    # ---------------------------------

    def simulate(self):

        return self.channel(
            batch_size=self.batch_size,
            num_time_steps=self.time_steps,
            sampling_frequency=self.sampling_frequency
        )

    # ---------------------------------
    # Validate antenna geometry
    # ---------------------------------

    def validate_geometry(self):

        positions = self.bs_array.ant_pos

        positions = positions.detach().cpu().numpy()

        distances = np.linalg.norm(
            np.diff(positions, axis=0),
            axis=1
        )

        wavelength = (
            299792458 / self.carrier_frequency
        )

        spacing_ratio = distances / wavelength

        return {
            "antenna_count": int(len(positions)),
            "mean_spacing_wavelengths": float(
                np.mean(spacing_ratio)
            ),
            "min_spacing_wavelengths": float(
                np.min(spacing_ratio)
            ),
            "max_spacing_wavelengths": float(
                np.max(spacing_ratio)
            )
        }

    # ---------------------------------
    # Angular distribution
    # ---------------------------------

    def angular_statistics(self):

        aod_rad = self.channel._aod.detach().cpu().numpy()
        aoa_rad = self.channel._aoa.detach().cpu().numpy()

        def circular_statistics(angles_rad):

            sin_mean = np.mean(np.sin(angles_rad))
            cos_mean = np.mean(np.cos(angles_rad))

            # Circular mean
            mean_rad = np.arctan2(sin_mean, cos_mean)

            # Mean resultant length
            resultant_length = np.sqrt(
                sin_mean**2 + cos_mean**2
            )

            resultant_length = np.clip(
                resultant_length, 1e-12, 1.0
            )

            # Circular standard deviation
            std_rad = np.sqrt(
                -2.0 * np.log(resultant_length)
            )

            return (
                float(np.degrees(mean_rad)),
                float(np.degrees(std_rad))
            )

        aod_mean, aod_std = circular_statistics(aod_rad)
        aoa_mean, aoa_std = circular_statistics(aoa_rad)

        aod_deg = np.degrees(aod_rad)
        aoa_deg = np.degrees(aoa_rad)

        return {
            "aod_circular_mean_deg": aod_mean,
            "aod_circular_std_deg": aod_std,
            "aoa_circular_mean_deg": aoa_mean,
            "aoa_circular_std_deg": aoa_std,
            "angular_ray_count": int(aod_rad.size)
        }, aod_deg, aoa_deg
    # ---------------------------------
    # Spatial channel analysis
    # ---------------------------------

    def spatial_analysis(self, h):

        # First realization, receiver antenna

        # [transmit antennas, paths, time]

        channel = h[0, 0, 0, 0, :, :, :]

        # Frequency response at zero baseband frequency.
        # Retained as a narrowband diagnostic.

        channel_matrix = torch.sum(
            channel,
            dim=1
        )

        channel_matrix = (
            channel_matrix.detach().cpu().numpy()
        )

        # Antenna correlation across time

        centered = (
            channel_matrix
            - np.mean(channel_matrix, axis=1, keepdims=True)
        )

        covariance = (
            centered @ centered.conj().T
        ) / self.time_steps

        diagonal = np.real(np.diag(covariance))

        denominator = np.sqrt(
            np.outer(diagonal, diagonal)
        )

        correlation = np.abs(
            covariance / np.maximum(denominator, 1e-12)
        )

        np.fill_diagonal(correlation, 0)

        # Beam response

        beam_response = (
            self.codebook.conj()
            @ channel_matrix
        )

        beam_power = np.abs(beam_response) ** 2

        return correlation, beam_power

    # ---------------------------------
    # Metrics
    # ---------------------------------

    def evaluate(
        self,
        geometry,
        angular,
        correlation,
        beam_power
    ):

        optimal_beams = np.argmax(
            beam_power,
            axis=0
        )

        optimal_power = np.max(
            beam_power,
            axis=0
        )

        switches = np.sum(
            np.diff(optimal_beams) != 0
        )

        metrics = {

            **geometry,

            **angular,

            "mean_off_diagonal_correlation": float(
                np.mean(correlation)
            ),

            "maximum_off_diagonal_correlation": float(
                np.max(correlation)
            ),

            "average_optimal_beam_power": float(
                np.mean(optimal_power)
            ),

            "optimal_beam_switches": int(switches),

            "beam_switch_rate_hz": float(
                switches /
                (self.time_steps / self.sampling_frequency)
            )
        }

        return metrics, optimal_beams, optimal_power

    # ---------------------------------
    # Visualizations
    # ---------------------------------

    def plot_angular_distribution(self, aod, aoa):

        plt.figure(figsize=(12, 5))

        plt.hist(
            aod.flatten(),
            bins=40,
            alpha=0.6,
            label="AoD"
        )

        plt.hist(
            aoa.flatten(),
            bins=40,
            alpha=0.6,
            label="AoA"
        )

        plt.xlabel("Angle (degrees)")
        plt.ylabel("Ray count")

        plt.title("CDL-A Angular Distribution")

        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        plt.savefig(
            self.output_dir / "cdl_angular_distribution.png",
            dpi=180
        )

        plt.show()

    def plot_correlation(self, correlation):

        plt.figure(figsize=(9, 7))

        plt.imshow(
            correlation,
            origin="lower",
            aspect="auto",
            vmin=0,
            vmax=1
        )

        plt.colorbar(label="Correlation magnitude")

        plt.xlabel("Transmit antenna")
        plt.ylabel("Transmit antenna")

        plt.title("CDL-A Spatial Channel Correlation")

        plt.tight_layout()

        plt.savefig(
            self.output_dir / "cdl_spatial_correlation.png",
            dpi=180
        )

        plt.show()

    def plot_beam_selection(self, beams):

        time_ms = (
            np.arange(self.time_steps)
            / self.sampling_frequency
        ) * 1000

        plt.figure(figsize=(12, 5))

        plt.plot(
            time_ms,
            self.beam_angles[beams]
        )

        plt.xlabel("Time (ms)")
        plt.ylabel("Beam angle (degrees)")

        plt.title("CDL-A Optimal Beam Selection")

        plt.grid(True)
        plt.tight_layout()

        plt.savefig(
            self.output_dir / "cdl_validated_beam_selection.png",
            dpi=180
        )

        plt.show()


if __name__ == "__main__":

    validator = CDLSpatialValidator()

    print("\nNEURALBEAM 6G")
    print("=" * 55)

    print("Experiment 004B: CDL-A Spatial Validation")

    print("\nGenerating channel...")

    h, tau = validator.simulate()

    print("Channel shape:", tuple(h.shape))
    print("Delay shape:", tuple(tau.shape))

    geometry = validator.validate_geometry()

    angular, aod, aoa = validator.angular_statistics()

    correlation, beam_power = (
        validator.spatial_analysis(h)
    )

    metrics, beams, power = validator.evaluate(
        geometry,
        angular,
        correlation,
        beam_power
    )

    print("\nVALIDATION METRICS")
    print("=" * 55)

    for key, value in metrics.items():

        print(f"{key}: {value}")

    print("\nGenerating visualizations...")

    validator.plot_angular_distribution(aod, aoa)

    validator.plot_correlation(correlation)

    validator.plot_beam_selection(beams)

    print("\nExperiment 004B completed.")