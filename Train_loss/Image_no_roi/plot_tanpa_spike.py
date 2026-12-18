from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent / "hasil"
SCENARIOS = ("A-E-I", "A-E-J", "A-F-I", "A-F-J", "B-E-I", "B-E-J", "B-F-I", "B-F-J")


def hide_spikes(loss):
    # ponytail: hanya lonjakan satu epoch > 0,008 di kedua sisi; tinjau manual pola lain.
    jumps = np.diff(loss)
    spikes = np.flatnonzero((jumps[:-1] > 0.008) & (jumps[1:] < -0.008)) + 1
    keep = np.ones(loss.size, dtype=bool)
    keep[spikes] = False
    return keep, spikes


def main():
    assert hide_spikes(np.array([0.29, 0.32, 0.28]))[0].tolist() == [True, False, True]
    OUTPUT.mkdir(exist_ok=True)
    for scenario, name in enumerate(SCENARIOS, 1):
        for fold in range(1, 6):
            path = ROOT / f"IMAGE NO ROI/RESULT-2/output-{name}/history_metrics_fold{fold}.npz"
            with np.load(path, allow_pickle=False) as data:
                loss = np.asarray(data["train_loss"], dtype=float)
            if loss.ndim != 1 or not loss.size or not np.isfinite(loss).all():
                raise ValueError(f"train_loss tidak valid: {path}")
            keep, spikes = hide_spikes(loss)
            fig, ax = plt.subplots(figsize=(12, 4.5))
            ax.plot(np.arange(1, len(loss) + 1)[keep], loss[keep], color="#2a78d6", linewidth=1.5)
            ax.xaxis.set_major_locator(MultipleLocator(100))
            ax.tick_params(axis="x", labelrotation=90, labelsize=7)
            ax.set(xlim=(0, len(loss)), title=f"Training Loss (S{scenario}) - fold {fold}", xlabel="Epoch", ylabel="Training loss")
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            fig.savefig(OUTPUT / f"train_loss_S{scenario}_fold{fold}.png", dpi=180, bbox_inches="tight")
            plt.close(fig)
            if len(spikes):
                print(f"S{scenario} fold {fold}: epoch {(spikes + 1).tolist()}")


if __name__ == "__main__":
    main()
