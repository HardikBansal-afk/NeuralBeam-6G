import numpy as np
import matplotlib.pyplot as plt


class BeamformingSimulator:

    def __init__(self, num_antennas=64, num_beams=64):

        self.num_antennas = num_antennas
        self.num_beams = num_beams

        self.wavelength = 1.0
        self.spacing = self.wavelength / 2

        self.beam_angles = np.linspace(
            -60, 60, num_beams
        )

        self.antenna_indices = np.arange(num_antennas)

        self.beam_codebook = self._generate_codebook()

    def _steering_vector(self, angle):

        theta = np.radians(angle)

        phase = (
            2 * np.pi
            * self.spacing
            / self.wavelength
            * self.antenna_indices
            * np.sin(theta)
        )

        return np.exp(1j * phase) / np.sqrt(
            self.num_antennas
        )

    def _generate_codebook(self):

        return np.array([
            self._steering_vector(angle)
            for angle in self.beam_angles
        ])

    def select_beam(self, user_angle):

        channel = self._steering_vector(user_angle)

        received_power = np.abs(
            self.beam_codebook.conj() @ channel
        ) ** 2

        optimal_index = np.argmax(received_power)

        return (
            self.beam_angles[optimal_index],
            received_power[optimal_index],
            received_power
        )

    def simulate_mobility(self):

        user_angles = np.linspace(-50, 50, 200)

        selected_beams = []
        received_powers = []

        for angle in user_angles:

            beam, power, _ = self.select_beam(angle)

            selected_beams.append(beam)
            received_powers.append(power)

        return (
            user_angles,
            np.array(selected_beams),
            np.array(received_powers)
        )


if __name__ == "__main__":

    simulator = BeamformingSimulator()

    angles, beams, powers = simulator.simulate_mobility()
    beam_errors = beams - angles
    mae = np.mean(np.abs(beam_errors))
    rmse = np.sqrt(np.mean(beam_errors ** 2))
    beam_switches = np.sum(np.diff(beams) != 0)
    switching_frequency = beam_switches / len(beams)
    print("\nPERFORMANCE METRICS")
    print("=" * 40)
    print(f"Mean Absolute Error: {mae:.4f} degrees")
    print(f"Root Mean Square Error: {rmse:.4f} degrees")
    print(f"Beam Switches: {beam_switches}")
    print(f"Switching Frequency: {switching_frequency:.4f}")
    print(f"Average Received Power: {np.mean(powers):.6f}")
    print("NEURALBEAM 6G")
    print("=" * 40)
    print("Antennas:", simulator.num_antennas)
    print("Candidate beams:", simulator.num_beams)
    print("Average received power:", np.mean(powers))
    print("Minimum received power:", np.min(powers))
    plt.figure(figsize=(12, 5))
    plt.plot(angles, beams, label="Selected beam")
    plt.plot(angles, angles, "--", label="Actual user angle")
    plt.xlabel("User angle (degrees)")
    plt.ylabel("Beam angle (degrees)")
    plt.title("NeuralBeam 6G - Conventional Beam Selection")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("results/beam_selection.png", dpi=150)
    plt.show()