import numpy as np
import pandas as pd
import pytest

from src.wage_analysis import (
    descriptive_summary,
    effect_percent,
    fit_did,
    prepare_features,
    validate_data,
)


def make_data(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for region in ["Tomsk", "Krasnoyarsk"]:
        for year in [2015, 2020]:
            for _ in range(80):
                female = int(rng.integers(0, 2))
                higher = int(rng.integers(0, 2))
                experience = float(rng.integers(0, 36))
                post = int(year == 2020)
                treated = int(region == "Krasnoyarsk")
                log_wage = (
                    9.5
                    + 0.25 * post
                    + 0.15 * treated
                    + 0.08 * post * treated
                    - 0.25 * female
                    + 0.20 * higher
                    + 0.015 * experience
                    + rng.normal(0, 0.2)
                )
                rows.append(
                    {
                        "wage": float(np.exp(log_wage)),
                        "year": year,
                        "region": region,
                        "female": female,
                        "higher_education": higher,
                        "experience_years": experience,
                        "bonus": int(rng.integers(0, 2)),
                        "children": int(rng.integers(0, 2)),
                        "married": int(rng.integers(0, 2)),
                        "urban": int(rng.integers(0, 2)),
                    }
                )
    return pd.DataFrame(rows)


def test_prepare_features() -> None:
    prepared = prepare_features(make_data())
    assert {"ln_wage", "post", "krasnoyarsk", "experience_sq"} <= set(
        prepared.columns
    )
    assert np.isfinite(prepared["ln_wage"]).all()


def test_did_model_contains_interaction() -> None:
    model = fit_did(make_data(), with_controls=False)
    assert "krasnoyarsk:post" in model.params.index
    assert model.nobs == 320


def test_descriptive_summary_has_four_cells() -> None:
    summary = descriptive_summary(make_data())
    assert len(summary) == 4
    assert summary["observations"].sum() == 320


def test_exact_percentage_transform() -> None:
    assert effect_percent(np.log(1.2)) == pytest.approx(20.0)


def test_validation_rejects_nonpositive_wage() -> None:
    data = make_data()
    data.loc[0, "wage"] = 0
    with pytest.raises(ValueError, match="positive"):
        validate_data(data)

