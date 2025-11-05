#!/usr/bin/env python3
import argparse
import json
import os
from glob import glob

import matplotlib.pyplot as plt
import pandas as pd


def find_prediction_files(search_dirs):
    candidates = []
    for base in search_dirs:
        base = os.path.abspath(base)
        if not os.path.isdir(base):
            continue
        for path in glob(os.path.join(base, "**", "predictions.csv"), recursive=True):
            ticker = os.path.basename(os.path.dirname(path))
            candidates.append((ticker, path))
    return candidates


def maybe_load_profit_stats(results_dir):
    stats_path = os.path.join(results_dir, "profit_stats.json")
    if os.path.exists(stats_path):
        try:
            with open(stats_path, "r") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def plot_predictions(ticker, df, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    
    if "date" in df.columns:
        x = pd.to_datetime(df["date"])  # robust to already-datetime
    else:
        x = pd.RangeIndex(0, len(df))

    # actual
    if "actual" in df.columns:
        ax.plot(x, df["actual"], label="actual", color="#444")

    # models
    for col in [c for c in df.columns if c.lower() in ("arima", "lstm", "multidqn")]:
        ax.plot(x, df[col], label=col)

    ax.set_title(f"{ticker}: Forecast vs Actual")
    ax.set_xlabel("date")
    ax.set_ylabel("price")
    ax.legend()
    fig.tight_layout()
    out_path = os.path.join(out_dir, f"{ticker}_forecast.png")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def annotate_profit(ax, stats):
    try:
        profit = stats.get("total_profit", None)
        if profit is not None:
            ax.text(0.02, 0.98, f"total_profit: {profit:,.0f}", transform=ax.transAxes,
                    va="top", ha="left", fontsize=10, bbox=dict(facecolor="white", alpha=0.6))
    except Exception:
        pass


def plot_profit_curve(ticker, df, out_dir, stats=None):
    os.makedirs(out_dir, exist_ok=True)
    # If we have an incremental profit column, plot cumulative; otherwise skip.
    profit_cols = [c for c in df.columns if "profit" in c.lower()]
    if not profit_cols:
        return None

    series = df[profit_cols[0]].cumsum()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(series.index, series.values, label="cumulative profit")
    ax.set_title(f"{ticker}: Cumulative Profit")
    ax.set_xlabel("index")
    ax.set_ylabel("profit")
    ax.legend()
    if stats:
        annotate_profit(ax, stats)
    fig.tight_layout()
    out_path = os.path.join(out_dir, f"{ticker}_profit.png")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Generate README screenshots from predictions.")
    parser.add_argument("--search-dirs", nargs="+", default=["agents/trained_models", "results"],
                        help="Directories to search for predictions.csv")
    parser.add_argument("--out-dir", default="docs/images", help="Output directory for images")
    args = parser.parse_args()

    files = find_prediction_files(args.search_dirs)
    if not files:
        print("No predictions.csv files found. Make sure to run models first.")
        return

    os.makedirs(args.out_dir, exist_ok=True)

    for ticker, csv_path in files:
        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            print(f"Skipping {csv_path}: {e}")
            continue

        out = plot_predictions(ticker, df, args.out_dir)
        stats = maybe_load_profit_stats(os.path.dirname(csv_path))
        profit = plot_profit_curve(ticker, df, args.out_dir, stats)
        print(f"Saved: {out}{' and ' + profit if profit else ''}")


if __name__ == "__main__":
    main()


