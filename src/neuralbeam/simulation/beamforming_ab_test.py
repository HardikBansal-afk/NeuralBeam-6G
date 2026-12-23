import json
import numpy as np
import torch

from neuralbeam.simulation.ofdm_beamforming import (
    OFDMBeamformingSimulator
)


def calculate_metrics(beam_power, convention):

    optimal_beams = torch.argmax(beam_power, dim=0)
    optimal_power = torch.amax(beam_power, dim=0)

    average_beam_power = torch.mean(
        beam_power,
        dim=(1, 2)
    )

    common_beam = torch.argmax(average_beam_power).item()

    common_power = beam_power[common_beam]

    oracle_average = torch.mean(optimal_power).item()
    common_average = torch.mean(common_power).item()

    power_loss_db = 10 * np.log10(
        max(oracle_average, 1e-12) /
        max(common_average, 1e-12)
    )

    num_subcarriers, num_times = optimal_beams.shape

    disagreement = []

    for t in range(num_times):

        counts = torch.bincount(
            optimal_beams[:, t],
            minlength=beam_power.shape[0]
        )

        dominant = torch.max(counts).item()

        disagreement.append(
            1 - dominant / num_subcarriers
        )

    return {
        "convention": convention,
        "unique_beams": int(torch.unique(optimal_beams).numel()),
        "common_beam": int(common_beam),
        "mean_beam_dispersion": float(np.mean(disagreement)),
        "maximum_beam_dispersion": float(np.max(disagreement)),
        "oracle_average_power": oracle_average,
        "common_average_power": common_average,
        "power_loss_db": float(power_loss_db)
    }


def main():

    print("=" * 65)
    print("NEURALBEAM 6G — BEAMFORMING A/B VALIDATION")
    print("=" * 65)

    torch.manual_seed(42)
    np.random.seed(42)

    simulator = OFDMBeamformingSimulator()

    h, tau = simulator.generate_channel()

    H = simulator.calculate_frequency_response(
        h,
        tau
    )

    codebook = torch.as_tensor(
        simulator.channel_simulator.codebook,
        dtype=torch.complex64,
        device=H.device
    )

    print("\nChannel shape:", tuple(H.shape))

    # Convention A: direct multiplication
    response_a = torch.einsum(
        "ba,akt->bkt",
        codebook,
        H
    )

    power_a = torch.abs(response_a) ** 2

    # Convention B: conjugated multiplication
    response_b = torch.einsum(
        "ba,akt->bkt",
        torch.conj(codebook),
        H
    )

    power_b = torch.abs(response_b) ** 2

    result_a = calculate_metrics(
        power_a,
        "direct"
    )

    result_b = calculate_metrics(
        power_b,
        "conjugated"
    )

    print("\nDIRECT CODEBOOK RESULTS")
    print("-" * 65)

    for key, value in result_a.items():
        print(f"{key}: {value}")

    print("\nCONJUGATED CODEBOOK RESULTS")
    print("-" * 65)

    for key, value in result_b.items():
        print(f"{key}: {value}")

    output = {
        "direct": result_a,
        "conjugated": result_b
    }

    with open(
        "results/beamforming_ab_test.json",
        "w"
    ) as f:

        json.dump(
            output,
            f,
            indent=4
        )

    print("\nA/B VALIDATION COMPLETED")


if __name__ == "__main__":
    main()