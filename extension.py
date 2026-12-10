"""Task #4 extension — replay the 301 saved classifier states.

Question the figure answers: *how do the predicted species regions change while
the classifier is being trained, and which flowers stay wrong at the end?*

Nothing is retrained here. ``data/learning_states.npz`` stores one (W, b) pair
per epoch and ``data/learning_history.csv`` stores the matching train/validation
accuracy. Each saved state is pushed through the same probe grid as Task #1, so
the frames differ only in the parameters, never in the data or the axes.

Run:
    python extension.py                # figures + animation
    python extension.py --no-gif       # figures only (faster)

Outputs (in --out, default ``outputs``):
    extension_replay.png     eight snapshots of the predicted regions
    extension_learning.png   accuracy history + the flowers still wrong at 300
    extension_replay.gif      the whole 301-state training run as an animation
"""

from pathlib import Path
import argparse
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import COLORS, INK, SPECIES, draw_frame

HERE = Path(__file__).resolve().parent
REPLAY_EPOCHS = (0, 5, 15, 40, 80, 150, 220, 300)


def build_problem():
    """Exactly the split, scaler and probe grid that main.py supplies."""
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(np.arange(len(y)), test_size=.3, stratify=y,
                                  random_state=42)
    scaler = StandardScaler().fit(X[train])
    xx, yy = np.meshgrid(np.linspace(.6, 7.3, 160), np.linspace(-.1, 2.8, 120))
    grid = np.c_[xx.ravel(), yy.ravel()]
    return X, y, train, val, scaler, xx, yy, grid


def load_states():
    blob = np.load(HERE / "data" / "learning_states.npz")
    return blob["weights"], blob["biases"]


def load_history():
    with open(HERE / "data" / "learning_history.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    epoch = np.array([int(float(r["epoch"])) for r in rows])
    train_acc = np.array([float(r["train_accuracy"]) for r in rows])
    val_acc = np.array([float(r["val_accuracy"]) for r in rows])
    return epoch, train_acc, val_acc


def predict_state(state, samples, scaler):
    """Species id of the highest score, for any (W, b) pair."""
    W, b = state
    return (scaler.transform(samples) @ np.asarray(W) + np.asarray(b)).argmax(axis=1)


def frame_grid(X, y, train, val, scaler, xx, yy, grid, weights, biases,
               epoch, train_acc, val_acc):
    """One figure with one panel per replayed epoch."""
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.4), layout="constrained")
    for ax, e in zip(np.ravel(axes), epoch):
        draw_frame(ax, (weights[e], biases[e]), grid, xx.shape, X, y, scaler=scaler)
        ax.set_title(f"epoch {e}   train {train_acc[e] * 100:.1f} %   "
                     f"val {val_acc[e] * 100:.1f} %", fontsize=10)
        ax.set_xlabel(r"$x_3$ · petal length (cm)", fontsize=8.5)
        ax.set_ylabel(r"$x_4$ · petal width (cm)", fontsize=8.5)
        ax.tick_params(labelsize=7.5)
    handles = [Patch(facecolor=COLORS[s], alpha=0.55, edgecolor=INK, linewidth=0.6,
                     label=f"predicted {s}") for s in SPECIES]
    handles.append(Line2D([], [], marker="o", linestyle="", markersize=4,
                          markerfacecolor="#666666", markeredgecolor="none",
                          label="measured flower"))
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=9,
               framealpha=1.0)
    fig.suptitle("Replaying saved classifier states: the regions move, the "
                 "flowers do not", fontsize=13)
    return fig


def learning_figure(X, y, train, val, scaler, xx, yy, grid, weights, biases,
                    history):
    """Left: accuracy per epoch.  Right: what is still wrong at state 300."""
    epoch, train_acc, val_acc = history
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14.5, 5.4), layout="constrained",
                                   gridspec_kw={"width_ratios": [1.1, 1]})

    # --- left: the recorded learning history -------------------------------
    axL.plot(epoch, train_acc * 100, color=COLORS["setosa"], lw=2.0,
             label="training (105 flowers)")
    axL.plot(epoch, val_acc * 100, color=COLORS["versicolor"], lw=2.0,
             ls="--", label="validation (45 flowers)")
    mark = list(REPLAY_EPOCHS)
    axL.plot(mark, train_acc[list(mark)] * 100, "o", ms=5.5,
             color=COLORS["setosa"], mec="white", mew=0.8, zorder=4)
    axL.plot(mark, val_acc[list(mark)] * 100, "s", ms=5.0,
             color=COLORS["versicolor"], mec="white", mew=0.8, zorder=4)
    for e, offset in ((0, (14, 14)), (15, (16, -36)), (300, (-92, -40))):
        axL.annotate(f"epoch {e}\n{train_acc[e] * 100:.1f} / "
                     f"{val_acc[e] * 100:.1f} %",
                     xy=(epoch[e], val_acc[e] * 100),
                     xytext=offset, textcoords="offset points",
                     fontsize=8, color=INK,
                     arrowprops=dict(arrowstyle="-", color="#999999", lw=0.8))
    axL.axhline(val_acc[-1] * 100, color="#BBBBBB", lw=0.8, ls=":")
    axL.set_xlabel("saved state / epoch")
    axL.set_ylabel("accuracy (%)")
    axL.set_ylim(20, 101)
    axL.set_xlim(-8, 310)
    axL.grid(alpha=0.25, lw=0.6)
    axL.set_title("Accuracy of every saved state\n(markers = replayed frames)",
                  fontsize=11)
    axL.legend(loc="lower right", fontsize=9, framealpha=1.0)

    # --- right: state 300 on the same probe grid ---------------------------
    last = len(weights) - 1
    draw_frame(axR, (weights[last], biases[last]), grid, xx.shape, X, y,
               scaler=scaler)
    pred = predict_state((weights[last], biases[last]), X, scaler)
    wrong = np.zeros(len(y), bool)
    wrong[val] = pred[val] != y[val]
    axR.scatter(X[val, 0], X[val, 1], s=54, facecolors="white", marker="o",
                edgecolors=INK, linewidths=0.9, zorder=5, label="validation flower")
    axR.scatter(X[wrong, 0], X[wrong, 1], s=190, facecolors="none", marker="o",
                edgecolors=INK, linewidths=1.6, zorder=6,
                label=f"validation error ({int(wrong.sum())})")
    axR.set_xlabel(r"$x_3$ · petal length (cm)")
    axR.set_ylabel(r"$x_4$ · petal width (cm)")
    axR.set_title(f"State 300: {int((~wrong[val]).sum())} of {len(val)} validation "
                  "flowers correct", fontsize=11)
    axR.legend(loc="upper left", fontsize=8.5, framealpha=1.0)

    lines = [f"{SPECIES[y[i]]} → {SPECIES[pred[i]]} at "
             f"({X[i, 0]:.1f}, {X[i, 1]:.1f}) cm" for i in np.flatnonzero(wrong)]
    axR.text(0.99, 0.03, "still wrong at state 300:\n" + "\n".join(lines),
             transform=axR.transAxes, ha="right", va="bottom", fontsize=7.6,
             color=INK, family="DejaVu Sans",
             bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#CCCCCC", lw=0.7))
    fig.suptitle("Training history and the flowers the linear model never fixes",
                 fontsize=13)
    return fig, [(X[i, 0], X[i, 1], SPECIES[y[i]], SPECIES[pred[i]])
                 for i in np.flatnonzero(wrong)]


def animation(X, y, scaler, xx, yy, grid, weights, biases, epoch, train_acc,
              val_acc, path, step=3, fps=12):
    fig, ax = plt.subplots(figsize=(6.6, 5.2), layout="constrained")
    frames = list(range(0, len(weights), step))
    if frames[-1] != len(weights) - 1:
        frames.append(len(weights) - 1)

    def render(i):
        ax.clear()
        the_epoch = frames[i]
        draw_frame(ax, (weights[the_epoch], biases[the_epoch]), grid, xx.shape,
                   X, y, scaler=scaler)
        ax.set_xlabel(r"$x_3$ · petal length (cm)")
        ax.set_ylabel(r"$x_4$ · petal width (cm)")
        ax.set_title(f"saved state {the_epoch} / {len(weights) - 1}\n"
                     f"train {train_acc[the_epoch] * 100:.1f} % · "
                     f"validation {val_acc[the_epoch] * 100:.1f} %", fontsize=10)
        return []

    anim = FuncAnimation(fig, render, frames=len(frames), interval=1000 / fps,
                         blit=False)
    fig.suptitle("Replaying the saved classifier states", fontsize=11)
    anim.save(str(path), writer=PillowWriter(fps=fps))
    plt.close(fig)
    return len(frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--no-gif", action="store_true")
    ap.add_argument("--step", type=int, default=3, help="epochs per animation frame")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    X, y, train, val, scaler, xx, yy, grid = build_problem()
    weights, biases = load_states()
    history = load_history()
    epoch, train_acc, val_acc = history

    # Sanity check: recompute the recorded accuracies from the saved states.
    worst = 0.0
    for e in (0, 15, 300):
        pred = predict_state((weights[e], biases[e]), X, scaler)
        worst = max(worst,
                    abs((pred[train] == y[train]).mean() - train_acc[e]),
                    abs((pred[val] == y[val]).mean() - val_acc[e]))
    print(f"states: {len(weights)}   history rows: {len(epoch)}   "
          f"max |csv - recomputed| = {worst:.2e}")

    fig = frame_grid(X, y, train, val, scaler, xx, yy, grid, weights, biases,
                     REPLAY_EPOCHS, train_acc, val_acc)
    fig.savefig(args.out / "extension_replay.png", dpi=150)
    plt.close(fig)
    print("SAVED extension_replay.png")

    fig, errors = learning_figure(X, y, train, val, scaler, xx, yy, grid,
                                  weights, biases, history)
    fig.savefig(args.out / "extension_learning.png", dpi=150)
    plt.close(fig)
    print("SAVED extension_learning.png")
    print("final validation errors:", errors)

    if not args.no_gif:
        n = animation(X, y, scaler, xx, yy, grid, weights, biases, epoch,
                      train_acc, val_acc, args.out / "extension_replay.gif",
                      step=args.step)
        print(f"SAVED extension_replay.gif ({n} frames)")


if __name__ == "__main__":
    main()
