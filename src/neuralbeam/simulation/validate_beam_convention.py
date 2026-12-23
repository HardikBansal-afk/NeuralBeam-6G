import inspect
import numpy as np
import torch

from neuralbeam.simulation.cdl_spatial_validation import CDLSpatialValidator


def main():

    print("=" * 65)
    print("NEURALBEAM 6G — BEAMFORMING CONVENTION VALIDATION")
    print("=" * 65)

    validator = CDLSpatialValidator()

    codebook = torch.as_tensor(
        validator.codebook,
        dtype=torch.complex64
    )

    print("\n1. CODEBOOK INFORMATION")
    print("-" * 65)

    print("Codebook shape:", tuple(codebook.shape))
    print("Number of beams:", codebook.shape[0])
    print("Number of antennas:", codebook.shape[1])

    norms = torch.linalg.vector_norm(codebook, dim=1)

    print("Minimum beam norm:", norms.min().item())
    print("Maximum beam norm:", norms.max().item())

    print("\nFirst three codebook vectors:")
    print(codebook[:3, :8])

    print("\n2. CODEBOOK CONSTRUCTION")
    print("-" * 65)

    print(inspect.getsource(CDLSpatialValidator))

    print("\n3. STEERING RESPONSE COMPARISON")
    print("-" * 65)

    num_beams, num_antennas = codebook.shape

    antenna_indices = torch.arange(
        num_antennas,
        dtype=torch.float32
    )

    beam_indices = torch.arange(num_beams)

    # Test both possible beamforming conventions.
    response_direct = torch.abs(
        torch.einsum(
            "ba,ba->b",
            codebook,
            codebook
        )
    )

    response_conjugate = torch.abs(
        torch.einsum(
            "ba,ba->b",
            torch.conj(codebook),
            codebook
        )
    )

    print(
        "Direct self-response mean:",
        response_direct.mean().item()
    )

    print(
        "Conjugated self-response mean:",
        response_conjugate.mean().item()
    )

    print("\n4. CODEBOOK CORRELATION")
    print("-" * 65)

    correlation = torch.abs(
        codebook @ torch.conj(codebook).T
    )

    correlation.fill_diagonal_(0)

    print(
        "Maximum off-diagonal correlation:",
        correlation.max().item()
    )

    print(
        "Mean off-diagonal correlation:",
        correlation.sum().item()
        / (num_beams * (num_beams - 1))
    )

    print("\n5. CODEBOOK PHASE STRUCTURE")
    print("-" * 65)

    for beam_index in [0, num_beams // 4,
                       num_beams // 2, 3 * num_beams // 4]:

        phases = torch.angle(
            codebook[beam_index]
        ).numpy()

        print(f"\nBeam {beam_index}:")
        print("First 8 phases:", np.round(phases[:8], 4))

        phase_differences = np.diff(
            np.unwrap(phases)
        )

        print(
            "Mean phase difference:",
            np.mean(phase_differences)
        )

    print("\n6. VALIDATION SUMMARY")
    print("-" * 65)

    print("All codebook values finite:",
          bool(torch.isfinite(codebook).all()))

    print("All beam norms approximately 1:",
          bool(torch.allclose(
              norms,
              torch.ones_like(norms),
              atol=1e-4
          )))

    print("\nBEAM CONVENTION INSPECTION COMPLETED")


if __name__ == "__main__":
    main()