"""Tiny percentile-based migraine likelihood predictor.

This is a deliberately simple heuristic, not a medical model.
Run it with:

    python migraine_predictor.py 6.5 8 3500
    python migraine_predictor.py 6.5, 8, 3500
"""

from __future__ import annotations

import argparse
from bisect import bisect_left


SLEEP_REFERENCE_HOURS = [4, 5, 6, 7, 8, 9, 10]
SCREENTIME_REFERENCE_HOURS = [0, 2, 4, 6, 8, 10]
STEPS_REFERENCE = [0, 1000, 3000, 5000, 7000, 9000, 11000, 13000, 20000, 30000]

LOW_RISK = 0.0
MEDIUM_RISK = 0.5
HIGH_RISK = 1.0
RISK_CATEGORIES = {
    LOW_RISK: "low",
    MEDIUM_RISK: "medium",
    HIGH_RISK: "high",
}


def percentile_rank(value: float, reference_values: list[float]) -> float:
    """Return a simple percentile rank from 0 to 1 using linear interpolation."""
    values = sorted(reference_values)

    if value <= values[0]:
        return 0.0
    if value >= values[-1]:
        return 1.0

    upper_index = bisect_left(values, value)
    lower_value = values[upper_index - 1]
    upper_value = values[upper_index]
    lower_percentile = (upper_index - 1) / (len(values) - 1)
    upper_percentile = upper_index / (len(values) - 1)

    position_between_values = (value - lower_value) / (upper_value - lower_value)
    return lower_percentile + position_between_values * (
        upper_percentile - lower_percentile
    )


def is_outside_percentile_band(
    percentile: float,
    lower_percentile: float,
    upper_percentile: float,
) -> bool:
    return percentile < lower_percentile or percentile > upper_percentile


def predict_migraine_risk(
    sleep: float,
    screentime: float,
    steps: float,
) -> tuple[float, str]:
    """Predict migraine risk as both a score and category."""
    if sleep < 0 or screentime < 0 or steps < 0:
        raise ValueError("sleep, screentime, and steps must all be non-negative")

    percentiles = [
        percentile_rank(sleep, SLEEP_REFERENCE_HOURS),
        percentile_rank(screentime, SCREENTIME_REFERENCE_HOURS),
        percentile_rank(steps, STEPS_REFERENCE),
    ]

    has_extreme_value = any(
        is_outside_percentile_band(percentile, 0.05, 0.95)
        for percentile in percentiles
    )
    if has_extreme_value:
        return HIGH_RISK, RISK_CATEGORIES[HIGH_RISK]

    moderate_value_count = sum(
        is_outside_percentile_band(percentile, 0.25, 0.75)
        for percentile in percentiles
    )
    if moderate_value_count >= 2:
        return MEDIUM_RISK, RISK_CATEGORIES[MEDIUM_RISK]

    return LOW_RISK, RISK_CATEGORIES[LOW_RISK]


def predict_migraine_likelihood(
    sleep: float,
    screentime: float,
    steps: float,
) -> float:
    """Predict migraine likelihood as a score between 0 and 1."""
    score, _category = predict_migraine_risk(sleep, screentime, steps)
    return score


def parse_measurements(raw_values: list[str]) -> tuple[float, float, float]:
    """Parse three values from either space-separated or comma-separated input."""
    values = " ".join(raw_values).replace(",", " ").split()

    if len(values) != 3:
        raise argparse.ArgumentTypeError(
            "expected three values: sleep, screentime, and steps"
        )

    try:
        sleep, screentime, steps = (float(value) for value in values)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "sleep, screentime, and steps must be numbers"
        ) from error

    return sleep, screentime, steps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict migraine likelihood from sleep, screentime, and steps."
    )
    parser.add_argument(
        "values",
        nargs="+",
        help="Sleep, screentime, and steps. Commas are optional.",
    )
    args = parser.parse_args()

    try:
        args.sleep, args.screentime, args.steps = parse_measurements(args.values)
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))

    return args


def main() -> None:
    args = parse_args()
    score, category = predict_migraine_risk(
        sleep=args.sleep,
        screentime=args.screentime,
        steps=args.steps,
    )
    print(f"score: {score}")
    print(f"category: {category}")


if __name__ == "__main__":
    main()
