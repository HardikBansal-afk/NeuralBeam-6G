from __future__ import annotations

import json
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path.cwd()

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "mobility"
    / "multi_seed_speed_005_14"
    / "multi_seed_speed_report.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "mobility"
    / "paired_analysis_005_15"
)

SPEEDS = [5.0, 10.0, 20.0, 30.0]

SEEDS = [
    13101,
    13102,
    13103,
    13104,
    13105,
]

HORIZONS = ["1ms", "2ms", "5ms"]

T_CRITICAL_DF4 = 2.776445


def load_report() -> dict:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    return json.loads(INPUT_PATH.read_text())


def extract_matrix(
    report: dict,
    horizon: str,
) -> np.ndarray:

    matrix = np.zeros(
        (len(SEEDS), len(SPEEDS)),
        dtype=np.float64,
    )

    for speed_index, speed in enumerate(SPEEDS):

        results = report["speed_summary"][
            str(speed)
        ]["metrics"]

        realization_list = report["realizations"]

        for seed_index, seed in enumerate(SEEDS):

            matches = [
                item
                for item in realization_list
                if (
                    item["speed_mps"] == speed
                    and item["seed"] == seed
                )
            ]

            if len(matches) != 1:
                raise ValueError(
                    f"Expected one realization for "
                    f"speed={speed}, seed={seed}"
                )

            matrix[seed_index, speed_index] = (
                matches[0]["transition_rates"][horizon]
            )

    return matrix


def paired_comparison(
    lower: np.ndarray,
    upper: np.ndarray,
) -> dict:

    differences = upper - lower

    mean_difference = float(
        np.mean(differences)
    )

    std_difference = float(
        np.std(differences, ddof=1)
    )

    standard_error = (
        std_difference / np.sqrt(len(differences))
    )

    margin = (
        T_CRITICAL_DF4 * standard_error
    )

    return {
        "individual_differences": differences.tolist(),
        "mean_difference": mean_difference,
        "std_difference": std_difference,
        "standard_error": float(standard_error),
        "ci95_lower": float(
            mean_difference - margin
        ),
        "ci95_upper": float(
            mean_difference + margin
        ),
        "seeds_with_increase": int(
            np.count_nonzero(differences > 0)
        ),
        "seeds_with_decrease": int(
            np.count_nonzero(differences < 0)
        ),
        "seeds_unchanged": int(
            np.count_nonzero(differences == 0)
        ),
    }


def linear_trend(
    values: np.ndarray,
) -> dict:

    means = np.mean(
        values,
        axis=0,
    )

    slope, intercept = np.polyfit(
        SPEEDS,
        means,
        1,
    )

    correlation = np.corrcoef(
        SPEEDS,
        means,
    )[0, 1]

    return {
        "speed_means": means.tolist(),
        "slope_per_mps": float(slope),
        "intercept": float(intercept),
        "pearson_correlation": float(correlation),
    }


def main() -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = load_report()

    print("=" * 72)
    print("NEURALBEAM 6G — EXPERIMENT 005.15")
    print("PAIRED SPEED STATISTICAL ANALYSIS")
    print("=" * 72)

    output = {
        "experiment": "005.15",
        "title": "Paired Speed Statistical Analysis",
        "speeds_mps": SPEEDS,
        "seeds": SEEDS,
        "horizons": {},
    }

    comparisons = [
        (5.0, 10.0),
        (10.0, 20.0),
        (20.0, 30.0),
        (5.0, 30.0),
    ]

    for horizon in HORIZONS:

        matrix = extract_matrix(
            report,
            horizon,
        )

        horizon_output = {
            "transition_matrix": matrix.tolist(),
            "trend": linear_trend(matrix),
            "paired_comparisons": {},
        }

        print(f"\nHORIZON: {horizon}")

        print("\nPaired transition matrix:")
        print(matrix)

        for lower_speed, upper_speed in comparisons:

            lower_index = SPEEDS.index(
                lower_speed
            )

            upper_index = SPEEDS.index(
                upper_speed
            )

            comparison = paired_comparison(
                matrix[:, lower_index],
                matrix[:, upper_index],
            )

            key = (
                f"{lower_speed:g}_to_"
                f"{upper_speed:g}_mps"
            )

            horizon_output[
                "paired_comparisons"
            ][key] = comparison

            print(
                f"\n{key}: "
                f"mean difference="
                f"{comparison['mean_difference']:.5f}"
            )

            print(
                f"95% CI: "
                f"[{comparison['ci95_lower']:.5f}, "
                f"{comparison['ci95_upper']:.5f}]"
            )

            print(
                "Seeds increasing:",
                comparison["seeds_with_increase"],
            )

        print("\nLinear trend:")
        print(
            json.dumps(
                horizon_output["trend"],
                indent=2,
            )
        )

        output["horizons"][horizon] = horizon_output

    output["status"] = "COMPLETED"

    output_path = (
        OUTPUT_DIR
        / "paired_speed_analysis.json"
    )

    output_path.write_text(
        json.dumps(
            output,
            indent=2,
        )
    )

    print("\n" + "=" * 72)
    print("VALIDATION")
    print("=" * 72)

    print("Seeds matched across speeds: PASS")
    print("All three horizons analysed: PASS")
    print("Paired comparisons generated: PASS")
    print("Output:", output_path)

    print("005.15 completed.")


if __name__ == "__main__":
    main()