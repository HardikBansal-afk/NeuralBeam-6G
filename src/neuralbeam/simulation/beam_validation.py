import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


class BeamCodebookValidator:

    def __init__(self):

        # System configuration
        self.num_antennas = 64
        self.num_beams = 64

        self.spacing = 0.5

        # Angular coverage
        self.u_min = -0.95
        self.u_max = 0.95

        self.output_dir = Path("results")
        self.output_dir.mkdir(exist_ok=True)

        # Uniform direction cosine
        self.direction_cosines = np.linspace(
            self.u_min,
            self.u_max,
            self.num_beams
        )

        self.beam_angles = np.degrees(
            np.arcsin(self.direction_cosines)
        )

        self.antenna_indices = np.arange(
            self.num_antennas
        )

        self.codebook = self.generate_codebook()

    # ----------------------------------
    # Steering vectors
    # ----------------------------------

    def steering_vector(self, angle):

        u = np.sin(np.radians(angle))

        phase = (
            -2j * np.pi
            * self.spacing
            * self.antenna_indices
            * u
        )

        return (
            np.exp(phase)
            / np.sqrt(self.num_antennas)
        )

    # ----------------------------------
    # Generate codebook
    # ----------------------------------

    def generate_codebook(self):

        return np.asarray([
            self.steering_vector(angle)
            for angle in self.beam_angles
        ])

    # ----------------------------------
    # Calculate beam response
    # ----------------------------------

    def calculate_response(self):

        scan_angles = np.linspace(-90, 90, 1801)

        scan_u = np.sin(
            np.radians(scan_angles)
        )

        phase = (
            -2j * np.pi
            * self.spacing
            * self.antenna_indices[:, None]
            * scan_u[None, :]
        )

        steering_matrix = (
            np.exp(phase)
            / np.sqrt(self.num_antennas)
        )

        # Shape: (num_beams, num_scan_angles)
        response = np.abs(
            self.codebook.conj() @ steering_matrix
        ) ** 2

        response_db = 10 * np.log10(
            np.maximum(response, 1e-12)
        )

        return scan_angles, response_db

    # ----------------------------------
    # Beamwidth calculation
    # ----------------------------------

    def calculate_beamwidth(
        self,
        scan_angles,
        response_db
    ):

        beamwidths = []

        for beam_index, beam in enumerate(self.codebook):

            peak_angle = self.beam_angles[beam_index]

            steering = self.steering_vector(
                scan_angles
            ) if False else None

            row = response_db[beam_index]

            peak_index = np.argmax(row)

            peak_gain = row[peak_index]

            threshold = peak_gain - 3.0

            left = peak_index
            right = peak_index

            while left > 0 and row[left] >= threshold:
                left -= 1

            while (
                right < len(row) - 1
                and row[right] >= threshold
            ):
                right += 1

            beamwidth = (
                scan_angles[right]
                - scan_angles[left]
            )

            beamwidths.append(float(beamwidth))

        return beamwidths

    # ----------------------------------
    # Sidelobe analysis
    # ----------------------------------

    def calculate_sidelobe_level(
        self,
        scan_angles,
        response_db
    ):

        sidelobe_levels = []

        for beam_index, row in enumerate(response_db):

            peak_index = np.argmax(row)

            # Exclude main-lobe region
            exclusion = 25

            mask = np.ones(len(row), dtype=bool)

            left = max(0, peak_index - exclusion)
            right = min(len(row), peak_index + exclusion + 1)

            mask[left:right] = False

            sidelobes = row[mask]

            sidelobe_levels.append(
                float(np.max(sidelobes))
            )

        return sidelobe_levels

    # ----------------------------------
    # Validate codebook
    # ----------------------------------

    def evaluate(
        self,
        scan_angles,
        response_db
    ):

        norms = np.linalg.norm(
            self.codebook,
            axis=1
        )

        gram_matrix = (
            self.codebook
            @ self.codebook.conj().T
        )

        coherence = np.abs(gram_matrix)

        np.fill_diagonal(coherence, 0)

        max_coherence = np.max(coherence)

        diagonal_gain = np.abs(
            np.diag(gram_matrix)
        ) ** 2

        # Best beam for every scan direction
        best_indices = np.argmax(
            response_db,
            axis=0
        )

        best_beam_angles = self.beam_angles[
            best_indices
        ]

        errors = np.abs(
            best_beam_angles - scan_angles
        )

        supported_region = (
            (scan_angles >= self.beam_angles[0])
            &
            (scan_angles <= self.beam_angles[-1])
        )

        beamwidths = self.calculate_beamwidth(
            scan_angles,
            response_db
        )

        sidelobe_levels = self.calculate_sidelobe_level(
            scan_angles,
            response_db
        )

        return {

            "mean_vector_norm": float(np.mean(norms)),

            "minimum_vector_norm": float(np.min(norms)),

            "maximum_vector_norm": float(np.max(norms)),

            "maximum_interbeam_coherence": float(
                max_coherence
            ),

            "mean_aligned_gain": float(
                np.mean(diagonal_gain)
            ),

            "minimum_aligned_gain": float(
                np.min(diagonal_gain)
            ),

            "maximum_aligned_gain": float(
                np.max(diagonal_gain)
            ),

            "supported_sector_coverage_error_deg": float(
                np.mean(errors[supported_region])
            ),

            "full_visible_sector_coverage_error_deg": float(
                np.mean(errors)
            ),

            "mean_3db_beamwidth_deg": float(
                np.mean(beamwidths)
            ),

            "mean_peak_sidelobe_level_db": float(
                np.mean(sidelobe_levels)
            )
        }

    # ----------------------------------
    # Visualization 1
    # ----------------------------------

    def plot_beam_patterns(
        self,
        scan_angles,
        response_db
    ):

        plt.figure(figsize=(14, 7))

        selected_beams = [
            0, 8, 16, 24, 32, 40, 48, 56, 63
        ]

        for index in selected_beams:

            plt.plot(
                scan_angles,
                response_db[index],
                label=f"Beam {index}"
            )

        plt.xlabel("Azimuth angle (degrees)")
        plt.ylabel("Normalized array gain (dB)")

        plt.title(
            "NeuralBeam 6G - ULA Beam Pattern Validation"
        )

        plt.legend()
        plt.grid(True)

        plt.tight_layout()

        plt.savefig(
            self.output_dir / "beam_patterns.png",
            dpi=200
        )

        plt.show()

    # ----------------------------------
    # Visualization 2
    # ----------------------------------

    def plot_heatmap(
        self,
        scan_angles,
        response_db
    ):

        plt.figure(figsize=(14, 7))

        plt.imshow(
            response_db,
            aspect="auto",
            origin="lower",
            extent=[
                scan_angles[0],
                scan_angles[-1],
                0,
                self.num_beams
            ],
            cmap="viridis",
            vmin=-40,
            vmax=0
        )

        plt.colorbar(
            label="Normalized gain (dB)"
        )

        plt.xlabel("Azimuth angle (degrees)")
        plt.ylabel("Beam index")

        plt.title(
            "NeuralBeam 6G - Spatial Beam Coverage"
        )

        plt.tight_layout()

        plt.savefig(
            self.output_dir / "beam_coverage_heatmap.png",
            dpi=200
        )

        plt.show()

    # ----------------------------------
    # Visualization 3
    # ----------------------------------

    def plot_codebook(self):

        plt.figure(figsize=(12, 5))

        plt.scatter(
            self.beam_angles,
            np.arange(self.num_beams)
        )

        plt.xlabel("Beam direction (degrees)")
        plt.ylabel("Beam index")

        plt.title(
            "NeuralBeam 6G - 64 Beam Codebook"
        )

        plt.grid(True)

        plt.tight_layout()

        plt.savefig(
            self.output_dir / "beam_codebook.png",
            dpi=200
        )

        plt.show()


# ----------------------------------
# Main
# ----------------------------------

if __name__ == "__main__":

    validator = BeamCodebookValidator()

    print("\nNEURALBEAM 6G")
    print("=" * 55)

    print("Experiment 004A: Spatial Beamforming Validation")

    print("\nSYSTEM CONFIGURATION")

    print("Antennas:", validator.num_antennas)

    print("Candidate beams:", validator.num_beams)

    print("Antenna spacing:", validator.spacing, "wavelengths")

    print(
        "Angular coverage:",
        f"{validator.beam_angles[0]:.2f}° to",
        f"{validator.beam_angles[-1]:.2f}°"
    )

    scan_angles, response_db = (
        validator.calculate_response()
    )

    metrics = validator.evaluate(
        scan_angles,
        response_db
    )

    print("\nVALIDATION METRICS")
    print("=" * 55)

    for key, value in metrics.items():

        print(f"{key}: {value:.8f}")

    print("\nGENERATING VISUALIZATIONS...")

    validator.plot_beam_patterns(
        scan_angles,
        response_db
    )

    validator.plot_heatmap(
        scan_angles,
        response_db
    )

    validator.plot_codebook()

    print("\nExperiment 004A completed.")