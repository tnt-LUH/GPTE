import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd

base_path = "results/trained_models"
file_name = "losses.csv"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot training losses from a single CSV file."
    )
    parser.add_argument(
        "--file_path",
        type=str,
        default="example/Run1",
        required=True,
        help="Path of model and run to be plotted",
    )
    parser.add_argument(
        "--plot_title", type=str, default="Training Losses", help="Plot title"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/visualizations",
        help="Save path for figure (e.g. figure.pdf)",
    )
    return parser.parse_args()


def parse_csv(path):
    df = pd.read_csv(path)
    return df[["epoch", "loss", "mmd", "mse", "kl", "l1"]]


def plot_subplots(df, title="Training Losses", output=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(title, fontsize=14)

    axes[0].plot(
        df["epoch"], df["loss"], label="Total Loss", color="black", linewidth=2
    )
    axes[0].plot(df["epoch"], df["mmd"], label="MMD", color="red", linestyle="--")
    axes[0].set_title("Total Loss and MMD", fontsize=12)
    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Loss Value", fontsize=12)
    axes[0].grid(True, linestyle=":")
    axes[0].legend(fontsize=11)

    axes[1].plot(df["epoch"], df["mse"], label="MSE", color="blue")
    axes[1].plot(df["epoch"], df["kl"], label="KL", color="green")
    axes[1].plot(df["epoch"], df["l1"], label="L1", color="orange")
    axes[1].set_title("MSE, KL, and L1 Losses", fontsize=12)
    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].set_ylabel("Loss Value", fontsize=12)
    axes[1].grid(True, linestyle=":")
    axes[1].legend(fontsize=11)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if output:
        plt.savefig(output, dpi=300, bbox_inches="tight")
    else:
        plt.show()


if __name__ == "__main__":
    args = parse_args()
    final_path = os.path.join(base_path, args.file_path, file_name)
    df = parse_csv(final_path)

    output_path = os.path.join(args.output, f"{args.plot_title.replace(' ', '_')}.pdf")
    os.makedirs(args.output, exist_ok=True)
    plot_subplots(df, title=args.plot_title, output=output_path)
