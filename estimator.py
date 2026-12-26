"""Estimate California house prices from the 1990 census, and measure how far off we are."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

HERE = Path(__file__).parent


def main() -> None:
    homes = fetch_california_housing(as_frame=True)
    x, y = homes.data, homes.target * 100_000  # the data is in units of $100,000
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)
    models = {
        "Linear regression": LinearRegression(),
        "Gradient boosting": HistGradientBoostingRegressor(
            max_iter=600, learning_rate=0.06, max_leaf_nodes=40, random_state=0
        ),
    }
    print(f"{len(x_train):,} areas to learn from, {len(x_test):,} to test on")
    for name, model in models.items():
        guess = model.fit(x_train, y_train).predict(x_test)
        error, r2 = mean_absolute_error(y_test, guess), r2_score(y_test, guess)
        print(f"{name:<18} average error ${error:,.0f}   R² {r2:.2f}")

    figure, axis = plt.subplots(figsize=(6.5, 6))
    axis.scatter(y_test / 1000, guess / 1000, s=7, alpha=0.25, color="#1f5c4d", linewidths=0)
    axis.plot([0, 500], [0, 500], color="#b4471f", linewidth=2, label="Perfect estimate")
    axis.set(xlabel="Actual price ($1,000)", ylabel="Estimated price ($1,000)", xlim=(0, 520), ylim=(0, 620))
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    (HERE / "docs").mkdir(exist_ok=True)
    figure.savefig(HERE / "docs/estimates.png", dpi=130)


if __name__ == "__main__":
    main()
