"""Build figures from coefficients reported in the original presentation."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "figures" / "did_reported_index.png"


def main() -> None:
    intercept = 9.7327
    post = 0.3269
    treated = 0.1812
    did = -1.175e-5

    values = {
        "Tomsk": [np.exp(intercept), np.exp(intercept + post)],
        "Krasnoyarsk": [
            np.exp(intercept + treated),
            np.exp(intercept + post + treated + did),
        ],
    }
    base = values["Tomsk"][0]
    indexed = {name: np.array(series) / base * 100 for name, series in values.items()}

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    colors = {"Tomsk": "#496A81", "Krasnoyarsk": "#B54B4B"}
    labels = {"Tomsk": "Томская область", "Krasnoyarsk": "Красноярский край"}

    for name, series in indexed.items():
        ax.plot(
            [2015, 2020],
            series,
            marker="o",
            linewidth=2.4,
            markersize=7,
            color=colors[name],
            label=labels[name],
        )

    ax.set(
        title="Предсказанные изменения по простой DiD-модели",
        xlabel="Год",
        ylabel="Индекс зарплаты, Томская область 2015 = 100",
        xticks=[2015, 2020],
    )
    ax.legend(frameon=False)
    ax.text(
        0.01,
        -0.23,
        "Расчёт по коэффициентам из исходной презентации. "
        "DiD-коэффициент ≈ 0.",
        transform=ax.transAxes,
        fontsize=9,
        color="#555555",
    )
    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
