"""Core estimation functions for the regional wage project."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


REQUIRED_COLUMNS = {
    "wage",
    "year",
    "region",
    "female",
    "higher_education",
    "experience_years",
    "bonus",
    "children",
    "married",
    "urban",
}

BINARY_COLUMNS = {
    "female",
    "higher_education",
    "bonus",
    "children",
    "married",
    "urban",
}

REGIONS = {"Krasnoyarsk", "Tomsk"}
YEARS = {2015, 2020}


def effect_percent(beta: float) -> float:
    """Convert a log-linear coefficient into an exact percentage difference."""
    return 100.0 * math.expm1(beta)


def validate_data(data: pd.DataFrame) -> None:
    """Raise a clear error when the processed dataset does not match the schema."""
    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if data.empty:
        raise ValueError("The dataset is empty.")

    if data[list(REQUIRED_COLUMNS)].isna().any().any():
        bad = data[list(REQUIRED_COLUMNS)].columns[
            data[list(REQUIRED_COLUMNS)].isna().any()
        ].tolist()
        raise ValueError(f"Missing values found in required columns: {bad}")

    if (data["wage"] <= 0).any():
        raise ValueError("All wage values must be positive before taking logs.")

    unknown_years = set(data["year"].unique()) - YEARS
    if unknown_years:
        raise ValueError(f"Unexpected years: {sorted(unknown_years)}")

    unknown_regions = set(data["region"].unique()) - REGIONS
    if unknown_regions:
        raise ValueError(f"Unexpected regions: {sorted(unknown_regions)}")

    for column in sorted(BINARY_COLUMNS):
        values = set(data[column].unique())
        if not values <= {0, 1}:
            raise ValueError(f"{column} must contain only 0 and 1; got {values}")

    if (data["experience_years"] < 0).any():
        raise ValueError("experience_years cannot be negative.")

    cells = data.groupby(["region", "year"], observed=True).size()
    expected_cells = pd.MultiIndex.from_product(
        [sorted(REGIONS), sorted(YEARS)], names=["region", "year"]
    )
    missing_cells = expected_cells.difference(cells.index)
    if len(missing_cells):
        raise ValueError(f"Missing region-year cells: {list(missing_cells)}")


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """Validate and create variables used by the regression models."""
    validate_data(data)
    result = data.copy()
    result["ln_wage"] = np.log(result["wage"])
    result["post"] = (result["year"] == 2020).astype(int)
    result["krasnoyarsk"] = (result["region"] == "Krasnoyarsk").astype(int)
    result["experience_sq"] = result["experience_years"] ** 2
    return result


def fit_ols(formula: str, data: pd.DataFrame):
    """Fit OLS with HC1 heteroskedasticity-robust standard errors."""
    return smf.ols(formula=formula, data=data).fit(cov_type="HC1")


def fit_baseline_models(data: pd.DataFrame) -> dict[str, object]:
    """Fit the four nested wage specifications used in the project."""
    prepared = prepare_features(data)
    formulas = {
        "minimal": (
            "ln_wage ~ post + female + krasnoyarsk"
        ),
        "human_capital": (
            "ln_wage ~ post + female + krasnoyarsk + bonus + "
            "experience_years + experience_sq + higher_education"
        ),
        "family_job": (
            "ln_wage ~ post + female + krasnoyarsk + bonus + "
            "experience_years + experience_sq + higher_education + "
            "children + married"
        ),
        "full": (
            "ln_wage ~ post + female + krasnoyarsk + bonus + "
            "experience_years + experience_sq + higher_education + "
            "children + married + urban"
        ),
    }
    return {name: fit_ols(formula, prepared) for name, formula in formulas.items()}


def fit_did(data: pd.DataFrame, with_controls: bool = True):
    """Estimate the two-period Difference-in-Differences specification."""
    prepared = prepare_features(data)
    formula = "ln_wage ~ krasnoyarsk * post"
    if with_controls:
        formula += (
            " + female + bonus + experience_years + experience_sq"
            " + higher_education + children + married + urban"
        )
    return fit_ols(formula, prepared)


def fit_gender_heterogeneity(data: pd.DataFrame):
    """Exploratory triple interaction with all lower-order terms included."""
    prepared = prepare_features(data)
    formula = (
        "ln_wage ~ C(krasnoyarsk) * C(post) * C(female)"
        " + bonus + experience_years + experience_sq"
        " + higher_education + children + married + urban"
    )
    return fit_ols(formula, prepared)


def descriptive_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Return a compact region-year table for EDA."""
    prepared = prepare_features(data)
    return (
        prepared.groupby(["region", "year"], observed=True)
        .agg(
            observations=("wage", "size"),
            mean_wage=("wage", "mean"),
            median_wage=("wage", "median"),
            female_share=("female", "mean"),
            higher_education_share=("higher_education", "mean"),
            mean_experience=("experience_years", "mean"),
        )
        .reset_index()
    )


def load_processed_data(path: str | Path) -> pd.DataFrame:
    """Load the local processed CSV and validate its public schema."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Processed data not found: {path}. "
            "See data/README.md for preparation instructions."
        )
    data = pd.read_csv(path)
    validate_data(data)
    return data

