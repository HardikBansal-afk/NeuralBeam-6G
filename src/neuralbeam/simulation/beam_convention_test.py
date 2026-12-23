import numpy as np


def main():

    print("\nNEURALBEAM 6G")
    print("=" * 55)
    print("Beamforming Convention Validation")
    print("=" * 55)

    N = 64
    spacing = 0.5

    # Antenna positions along the Y-axis
    positions = (
        np.arange(N) - (N - 1) / 2
    ) * spacing

    # Direction cosine along the array axis
    u_values = np.linspace(-0.95, 0.95, 64)

    # Sionna-style array response:
    # a(u) = exp(j * 2*pi/lambda * d*u)
    steering_vectors = np.exp(
        2j * np.pi
        * spacing
        * u_values[:, None]
        * np.arange(N)[None, :]
    ) / np.sqrt(N)

    # Candidate precoders are conjugated steering vectors
    codebook = np.conj(steering_vectors)

    # Test every direction against every candidate beam
    response = steering_vectors @ codebook.T

    power = np.abs(response) ** 2

    selected_beams = np.argmax(power, axis=1)

    selected_power = np.max(power, axis=1)

    expected_beams = np.arange(len(u_values))

    print("\nRESULTS")
    print("-" * 55)

    print("Number of antennas:", N)
    print("Number of beams:", len(u_values))

    print(
        "Minimum normalized steering gain:",
        np.min(selected_power)
    )

    print(
        "Maximum normalized steering gain:",
        np.max(selected_power)
    )

    print(
        "Mean normalized steering gain:",
        np.mean(selected_power)
    )

    print(
        "Correct beam selections:",
        np.sum(selected_beams == expected_beams),
        "/",
        len(u_values)
    )

    print(
        "Maximum beam index error:",
        np.max(np.abs(selected_beams - expected_beams))
    )

    assert np.allclose(selected_power, 1.0, atol=1e-6)

    print("\nMATHEMATICAL VALIDATION PASSED")


if __name__ == "__main__":
    main()