import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd

base_path = "results/trained_models"
file_name = "losses.csv"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare loss curves across three CSV files."
    )
    parser.add_argument(
        "--file_paths",
        nargs=3,
        required=True,
        help="Paths of models and runs to be plotted (e.g. example/Run1 example/Run2 example/Run3)",
    )
    parser.add_argument(
        "--titles",
        nargs=3,
        required=True,
        help="Titles for each subplot",
    )
    parser.add_argument(
        "--output_title",
        type=str,
        default="compare_losses",
        help="Filename for the saved figure (without extension)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/visualizations",
        help="Directory to save the figure",
    )
    parser.add_argument(
        "--smooth_window",
        type=int,
        default=5,
        help="Rolling window size for smoothing loss curves (1 = no smoothing)",
    )
    return parser.parse_args()


def parse_csv(path):
    df = pd.read_csv(path)
    return df[["epoch", "mse", "kl", "l1"]]


def smooth(series, window):
    return series.rolling(window, min_periods=1, center=True).mean()


def plot_three_logs(dfs, titles, output=None, smooth_window=5):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=False)

    for ax, df, title in zip(axes, dfs, titles):
        ax.plot(df["epoch"], smooth(df["kl"], smooth_window), label="KL", color="green")
        ax.plot(df["epoch"], smooth(df["mse"], smooth_window), label="MSE", color="blue")
        ax.plot(df["epoch"], smooth(df["l1"], smooth_window), label="L1", color="orange")
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Epoch", fontsize=12)
        ax.grid(True, linestyle=":")

    axes[0].set_ylabel("Loss Value", fontsize=12)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=3,
        frameon=False,
        fontsize=11,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.88])

    if output:
        plt.savefig(output, dpi=300, bbox_inches="tight")
    else:
        plt.show()


if __name__ == "__main__":
    args = parse_args()
    dfs = [parse_csv(os.path.join(base_path, p, file_name)) for p in args.file_paths]

    os.makedirs(args.output, exist_ok=True)
    output_path = os.path.join(
        args.output, f"{args.output_title.replace(' ', '_')}.pdf"
    )

    plot_three_logs(dfs, titles=args.titles, output=output_path, smooth_window=args.smooth_window)