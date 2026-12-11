"""Where are the errors? An experiment's out-of-fold residuals, split by group (lecture 5, part 5).

One number hides the pattern. This script splits an experiment's out-of-fold
error by document family and by predicted usability, and puts next to each
group the baseline that is not optional: the RMSE of predicting the mean label
for every photograph.

    python scripts/residuals.py --check                                  # TASK 3's check, toy data, seconds
    python scripts/residuals.py models/resnet18                          # by family and by prediction (TASK 3);
                                                                         #   the picture: models/resnet18/residuals.png
    python scripts/residuals.py models/resnet18 models/convnext_tiny_512 # several: per fold and by family, side by
                                                                         #   side (TASK 4); the picture: models/compare.png
"""
from __future__ import annotations

import argparse
import glob
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

BINS = [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0]            # predicted usability, for the residual-against-prediction table


def load_oof(folder: str) -> pd.DataFrame:
    """The four `*_val.csv` of an experiment folder, eval_ok rows only, plus a column `residual`."""
    files = sorted(glob.glob(f"{folder}/*_fold[0-9]_*_val.csv"))
    if len(files) != 4:
        raise SystemExit(f"{folder}: {len(files)} fold files, not 4 (is its training finished?)")
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d[d["eval_ok"] == 1].reset_index(drop=True)
    d["residual"] = d["usability"] - d["pred"]      # TODO 1: the residual of every photograph, label minus prediction (lecture 5)
    return d


def by_group(d: pd.DataFrame, column: str) -> pd.DataFrame:
    """One row per value of `column`, then a row "all": photographs, rmse, bias, baseline.

    rmse      the RMSE of the group's predictions
    bias      the mean residual: above 0 the model predicts too low, below 0 too high
    baseline  the RMSE of predicting mean_label, the mean label of all photographs, for each one of the group
    """
    mean_label = d["usability"].mean()
    rows = {}
    for key, g in list(d.groupby(column, observed=True)) + [("all", d)]:
        rows[key] = {"photographs": len(g),
                     "rmse": np.sqrt(np.mean(g["residual"] ** 2)),     # TODO 2: the RMSE of the group, from its residuals
                     "bias": g["residual"].mean(),     # TODO 3: the mean residual of the group
                     "baseline": np.sqrt(np.mean((g["usability"] - mean_label) ** 2))}  # TODO 4: the RMSE of predicting mean_label for every photograph of the group
    return pd.DataFrame.from_dict(rows, orient="index").astype({"photographs": int})


def by_prediction(d: pd.DataFrame) -> pd.DataFrame:
    """by_group on the predicted usability, cut into BINS: the residual plot as a table."""
    d = d.assign(predicted=pd.cut(d["pred"], BINS, include_lowest=True).astype(str))
    return by_group(d, "predicted")


def compare(folders: list[str]) -> pd.DataFrame:
    """RMSE by family, one column per experiment, and the baseline."""
    tables = {Path(f).name: by_group(load_oof(f), "family") for f in folders}
    out = pd.DataFrame({name: t["rmse"] for name, t in tables.items()})
    out.insert(0, "photographs", next(iter(tables.values()))["photographs"])
    out["baseline"] = next(iter(tables.values()))["baseline"]
    return out


# ---------------------------------------------------------------- the check

def check() -> bool:
    ok = True

    def report(passed: bool, what: str) -> None:
        nonlocal ok
        ok &= bool(passed)
        print(("PASS  " if passed else "FAIL  ") + what)

    # family a: predicted 0.1 too low everywhere; family b: wrong by 0.2, half up and half down
    y = np.array([0.9, 0.7, 0.5, 0.3, 0.8, 0.6, 0.4, 0.2])
    fam = ["a"] * 4 + ["b"] * 4
    pred = y - np.array([0.1, 0.1, 0.1, 0.1, 0.2, -0.2, 0.2, -0.2])
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for k in range(4):
                rows = pd.DataFrame({"image_id": [f"p{k}a", f"p{k}b", f"p{k}x"],
                                     "usability": [y[k], y[4 + k], 0.0], "eval_ok": [1, 1, 0],
                                     "family": ["a", "b", "a"], "pred": [pred[k], pred[4 + k], 1.0]})
                rows.to_csv(f"{tmp}/toy_fold{k}_seed42_val.csv", index=False)
            d = load_oof(tmp)
            report(len(d) == 8, "load_oof: four folds, eval_ok rows only")
            want = dict(zip([f"p{k}a" for k in range(4)] + [f"p{k}b" for k in range(4)], y - pred))
            got = dict(zip(d["image_id"], d["residual"]))
            report(all(abs(got[i] - want[i]) < 1e-9 for i in want), "residual = label - prediction")
        t = by_group(d, "family")
        report(list(t.index) == ["a", "b", "all"] and list(t["photographs"]) == [4, 4, 8],
               "by_group: a row per family, then all")
        report(np.allclose(t["rmse"].astype(float), [0.1, 0.2, np.sqrt(0.025)]), "rmse per group")
        report(np.allclose(t["bias"].astype(float), [0.1, 0.0, 0.05]),
               "bias: family a is predicted 0.1 too low (+0.1), family b's errors cancel (0)")
        base = [np.sqrt(np.mean((y[:4] - y.mean()) ** 2)), np.sqrt(np.mean((y[4:] - y.mean()) ** 2)), y.std()]
        report(np.allclose(t["baseline"].astype(float), base), "baseline: the mean label of ALL photographs, per group")
    except Exception as e:                                         # an unsolved TODO lands here
        report(False, f"{type(e).__name__}: {e}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description="Out-of-fold residuals of experiment folders, by group")
    ap.add_argument("folders", nargs="*")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        sys.exit(0 if check() else 1)
    if not a.folders:
        ap.error("give one or more experiment folders, or --check")
    pd.set_option("display.width", 120)
    if len(a.folders) == 1:
        d = load_oof(a.folders[0])
        t = by_group(d, "family")
        print(f"{a.folders[0]}: by family\n{t.round(3)}\n")
        print(f"{a.folders[0]}: by predicted usability\n{by_prediction(d).round(3)}")
        plot_one(d, t, f"{a.folders[0]}/residuals.png")
    else:
        folds = pd.DataFrame({Path(f).name: by_fold(f) for f in a.folders}).T
        print(f"RMSE per fold, and pooled out of fold\n{folds.round(4)}\n")
        family = compare(a.folders)
        print(f"RMSE by family, out of fold\n{family.round(3)}")
        plot_compare(folds, family, "models/compare.png")


# ---------------------------------------------------------------- the pictures (given)

def by_fold(folder: str) -> pd.Series:
    """Each fold's RMSE and the pooled one, from the four *_val.csv (eval_ok rows)."""
    files = sorted(glob.glob(f"{folder}/*_fold[0-9]_*_val.csv"))
    out = {}
    for f in files:
        d = pd.read_csv(f)
        d = d[d["eval_ok"] == 1]
        out[f"fold {f.split('_fold')[1][0]}"] = float(np.sqrt(np.mean((d["usability"] - d["pred"]) ** 2)))
    out["out of fold"] = float(np.sqrt(np.mean(load_oof(folder)["residual"] ** 2)))
    return pd.Series(out)


def plot_one(d: pd.DataFrame, t: pd.DataFrame, path: str) -> None:
    """The residual plot, one panel per family (lecture 5), and the family table as bars."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fams = sorted(d["family"].unique())
    fig, axes = plt.subplots(1, len(fams) + 1, figsize=(3.0 * (len(fams) + 1), 3.2))
    centres = (np.array(BINS[:-1]) + np.array(BINS[1:])) / 2
    for ax, fam in zip(axes, fams):
        g = d[d["family"] == fam]
        ax.scatter(d["pred"], d["residual"], s=3, color="#c3c2b7", linewidths=0)
        ax.scatter(g["pred"], g["residual"], s=5, color="#2a78d6", linewidths=0)
        mean = g.groupby(pd.cut(g["pred"], BINS, include_lowest=True), observed=False)["residual"].mean()
        ax.plot(centres, mean.to_numpy(), color="#104281", lw=2)
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.set_title(f"{fam}: RMSE {t.loc[fam, 'rmse']:.3f}, bias {t.loc[fam, 'bias']:+.3f}", fontsize=8.5)
        ax.set_xlabel("predicted ŷ", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("residual y − ŷ")
    ax = axes[-1]
    rows = [f for f in t.index if f != "all"]
    y = np.arange(len(rows))[::-1]
    ax.barh(y + 0.2, t.loc[rows, "baseline"].astype(float), height=0.38, color="#a8a79f", label="mean predictor")
    ax.barh(y - 0.2, t.loc[rows, "rmse"].astype(float), height=0.38, color="#2a78d6", label="this model")
    ax.set_yticks(y, rows)
    ax.set_title("RMSE by family", fontsize=8.5)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.12))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"\nthe picture: {path}")


def plot_compare(folds: pd.DataFrame, family: pd.DataFrame, path: str) -> None:
    """Per fold and by family, one bar per experiment; the mean predictor in grey."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
    runs = list(folds.index)
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.6 + 0.45 * max(len(folds.columns), len(family)) * len(runs)))
    for ax, table, title in ((axes[0], folds.T, "RMSE per fold, and pooled"), (axes[1], family, "RMSE by family")):
        series = ([("mean predictor", "#a8a79f")] if title.endswith("family") else []) + list(zip(runs, colours))
        rows = list(table.index)
        y = np.arange(len(rows))[::-1]
        h = 0.8 / len(series)
        for k, (name, colour) in enumerate(series):
            values = (table["baseline"] if name == "mean predictor" else table[name]).astype(float)
            yy = y + 0.4 - h * (k + 0.5)
            ax.barh(yy, values, height=h * 0.9, color=colour, label=name)
            for yi, v in zip(yy, values):
                ax.text(v, yi, f" {v:.3f}", va="center", fontsize=7.5)
        ax.set_yticks(y, rows)
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        ax.margins(x=0.15)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"\nthe picture: {path}")


if __name__ == "__main__":
    main()