"""Run the public analysis pipeline on a locally prepared RLMS sample."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.wage_analysis import (  # noqa: E402
    descriptive_summary,
    effect_percent,
    fit_baseline_models,
    fit_did,
    load_processed_data,
    prepare_features,
)


def save_model_table(models: dict[str, object], path: Path) -> None:
    rows: list[dict[str, object]] = []
    for model_name, model in models.items():
        for term in model.params.index:
            rows.append(
                {
                    "model": model_name,
                    "term": term,
                    "coefficient": model.params[term],
                    "robust_se": model.bse[term],
                    "p_value": model.pvalues[term],
                    "nobs": int(model.nobs),
                    "r_squared": model.rsquared,
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)


def main() -> None:
    data_path = ROOT / "data" / "processed" / "wage_sample.csv"
    figure_dir = ROOT / "reports" / "figures"
    table_dir = ROOT / "reports" / "tables"
    figure_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    data = load_processed_data(data_path)
    prepared = prepare_features(data)

    summary = descriptive_summary(data)
    summary.to_csv(table_dir / "descriptive_summary.csv", index=False)

    baseline_models = fit_baseline_models(data)
    save_model_table(baseline_models, table_dir / "baseline_models.csv")

    did_model = fit_did(data, with_controls=True)
    did_model.summary2().tables[1].to_csv(table_dir / "did_model.csv")

    did_term = "krasnoyarsk:post"
    print(f"DiD coefficient: {did_model.params[did_term]:.4f}")
    print(f"Exact percent effect: {effect_percent(did_model.params[did_term]):.2f}%")
    print(f"p-value: {did_model.pvalues[did_term]:.4f}")

    sns.set_theme(style="whitegrid")
    ax = sns.pointplot(
        data=prepared,
        x="year",
        y="wage",
        hue="region",
        errorbar=("ci", 95),
        dodge=0.08,
    )
    ax.set(
        title="Средняя зарплата по региону и году",
        xlabel="Год",
        ylabel="Средняя зарплата",
    )
    plt.tight_layout()
    plt.savefig(figure_dir / "generated_group_means.png", dpi=180)
    plt.close()


if __name__ == "__main__":
    main()

