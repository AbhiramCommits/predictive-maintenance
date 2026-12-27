"""Remaining useful life on NASA C-MAPSS FD001, the standard public benchmark.

    python src/cmapss_fd001.py

Downloads the data from NASA on the first run (12 MB, not committed). Models are
compared by cross-validation on the training engines; the 100 test engines are
scored once, on their last recorded cycle.
"""

import io
import urllib.request
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
DATA = Path("data/cmapss")
FILES = ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")
COLUMNS = ["engine", "cycle", "set1", "set2", "set3"] + [f"s{i}" for i in range(1, 22)]
WINDOW = 30
CAP = 125  # RUL is held at 125 early in life, as is usual on this benchmark
SEED = 42


def load():
    if not all((DATA / name).exists() for name in FILES):
        DATA.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=120) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        for name in FILES:
            (DATA / name).write_bytes(archive.read(name))
    train, test = (pd.read_csv(DATA / f, sep=r"\s+", header=None, names=COLUMNS) for f in FILES[:2])
    return train, test, pd.read_csv(DATA / FILES[2], header=None)[0].to_numpy(float)


def features(frame, sensors):
    """Last value, mean, spread and slope of each sensor over the last 30 cycles."""
    parts = []
    for _, engine in frame.groupby("engine", sort=True):
        values = engine[sensors]
        rolling = values.rolling(WINDOW, min_periods=2)
        slope = (values - values.shift(WINDOW - 1).fillna(values.iloc[0])) / WINDOW
        parts.append(
            pd.concat(
                [
                    values.add_suffix("_last"),
                    rolling.mean().bfill().add_suffix("_mean"),
                    rolling.std().bfill().add_suffix("_std"),
                    slope.add_suffix("_slope"),
                    engine[["cycle"]],
                ],
                axis=1,
            )
        )
    return pd.concat(parts)


def rmse(truth, guess):
    return float(np.sqrt(np.mean((np.asarray(truth) - guess) ** 2)))


def nasa_score(truth, guess):
    """The benchmark's own score. Late predictions cost more than early ones."""
    late = guess - truth
    return float(np.sum(np.where(late < 0, np.exp(-late / 13), np.exp(late / 10)) - 1))


def main():
    train, test, test_rul = load()
    sensors = [c for c in COLUMNS[5:] if train[c].std() > 1e-6 and train[c].nunique() > 2]
    x = features(train, sensors)
    y = (train.groupby("engine")["cycle"].transform("max") - train["cycle"]).clip(upper=CAP)
    x_test = features(test, sensors).loc[test.groupby("engine")["cycle"].idxmax()]

    models = {
        "Ridge": make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 4, 13))),
        "Random forest": RandomForestRegressor(
            150, min_samples_leaf=10, max_features=0.33, n_jobs=4, random_state=SEED
        ),
        "Gradient boosting": HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=200, min_samples_leaf=50, random_state=SEED
        ),
    }
    rows, guesses = [], {}
    for name, model in models.items():
        held_out = cross_val_predict(model, x, y, groups=train["engine"], cv=GroupKFold(5))
        guess = np.clip(model.fit(x, y).predict(x_test), 0, CAP)
        guesses[name] = guess
        rows.append(
            {
                "model": name,
                "cv_rmse": rmse(y, held_out),
                "test_rmse": rmse(test_rul, guess),
                "test_rmse_capped_labels": rmse(test_rul.clip(max=CAP), guess),
                "nasa_score": nasa_score(test_rul, guess),
            }
        )
    constant = np.full(len(test_rul), y.mean())
    rows.append(
        {
            "model": "Always the training mean",
            "cv_rmse": rmse(y, y.mean()),
            "test_rmse": rmse(test_rul, constant),
            "test_rmse_capped_labels": rmse(test_rul.clip(max=CAP), constant),
            "nasa_score": nasa_score(test_rul, constant),
        }
    )
    table = pd.DataFrame(rows).round(2)
    table.to_csv("results/cmapss_fd001.csv", index=False)
    print(table.to_string(index=False))

    best = table.loc[table["cv_rmse"].idxmin(), "model"]
    order = np.argsort(test_rul)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(test_rul[order], label="Actual", color="black")
    ax.plot(guesses[best][order], "o", ms=4, label=f"{best}, predicted", color="tab:blue")
    ax.set(xlabel="Test engine, sorted by actual RUL", ylabel="Cycles left", title="C-MAPSS FD001, 100 test engines")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/cmapss_fd001.png", dpi=130)


if __name__ == "__main__":
    main()
