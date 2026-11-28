"""Compare regenerated analysis tables with the archived reference results."""
from pathlib import Path
import argparse

import pandas as pd


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=root / "reproduced")
    args = parser.parse_args()
    references = sorted((root / "reference").glob("*.csv"))
    for expected in references:
        pd.testing.assert_frame_equal(
            pd.read_csv(expected), pd.read_csv(args.results / expected.name),
            check_exact=False, rtol=1e-10, atol=1e-12, obj=expected.name,
        )
    expected_figures = {
        "arrival_hour_profile": "arrival_profile", "brier_components": "brier_components",
        "calibration": "calibration", "common_risk_bands": "shared_risk_bands",
        "duration": "forest", "forecast_transfer": "stratum_transfer",
        "monthly_probabilities": "monthly_transfer", "reliability_by_block": "blocked_reliability",
        "survival": "survival", "survival_by_horizon": "landmark_surface",
    }
    for stem in expected_figures.values():
        path = args.results / "figures" / (stem + ".pdf")
        assert path.read_bytes().startswith(b"%PDF-"), path
    print(f"Verified {len(references)} reference tables and {len(expected_figures)} generated figures.")


if __name__ == "__main__":
    main()
