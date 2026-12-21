"""Plot per-episode training rewards from an existing LibSignal DTL log."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="Path to a *_DTL.log training log")
    parser.add_argument("--output", type=Path, help="Output PNG path (default: beside the log)")
    args = parser.parse_args()

    episodes, rewards = [], []
    with args.log.open(newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if len(row) == 9 and row[1] == "TRAIN":
                episodes.append(int(row[2]))
                rewards.append(float(row[5]))
    if not episodes:
        parser.error(f"No TRAIN reward rows found in {args.log}")

    output = args.output or args.log.with_name(f"{args.log.stem}_reward.png")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(episodes, rewards, linewidth=1)
    ax.set(xlabel="Episode", ylabel="Mean training reward", title="Training reward by episode")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"Saved {len(episodes)} episodes to {output}")


if __name__ == "__main__":
    main()
