"""Draw the figures from results/*.csv (run run_analysis.py first)."""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from analysis_lib import STAGES, STAGE_TITLES, CLASSES, MODELS

C3 = ["#257de0", "#f47230", "#00b894"]
NOISE_COLOR = dict(zip(CLASSES, C3))
MODEL_COLOR = dict(zip(MODELS, C3))
SEQ = LinearSegmentedColormap.from_list("blue", ["#eef5fd", "#84b9f3", "#257de0", "#0b3a73"])
LABEL = {"depolarizing": "Depolarizing", "amplitude_damping": "Amplitude damping", "phase_damping": "Phase damping"}
os.makedirs("figs", exist_ok=True)
R = "results"


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.25)


def fig_models():
    fig, ax = plt.subplots(figsize=(10, 4.2))
    w = 0.26
    for j, m in enumerate(MODELS):
        means, sds = [], []
        for s in STAGES:
            r = pd.read_csv(f"{R}/{s}_models.csv"); r = r[r.model == m]
            means.append(r.test_macro_f1.mean()); sds.append(r.test_macro_f1.std())
        x = np.arange(len(STAGES)) + (j - 1) * w
        ax.bar(x, means, w * 0.92, yerr=sds, color=MODEL_COLOR[m], label=m, capsize=3, error_kw=dict(lw=1, ecolor="#333"))
        for xi, v, sd in zip(x, means, sds):
            ax.text(xi, v + sd + 0.015, f"{v:.2f}", ha="center", fontsize=8)
    ax.axhline(1 / 3, color="#888", ls="--", lw=1); ax.text(-0.48, 0.345, "chance (0.33)", ha="left", fontsize=8, color="#555")
    ax.set_xticks(range(len(STAGES))); ax.set_xticklabels([STAGE_TITLES[s] for s in STAGES], fontsize=9)
    ax.set_ylabel("Macro-F1 on unseen conditions"); ax.set_ylim(0, 1.15); clean(ax)
    ax.legend(frameon=False, fontsize=9, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.28))
    ax.set_title("Classifier comparison (mean and spread over 5 random splits of the conditions)", fontsize=10)
    fig.tight_layout(); fig.savefig("figs/model_comparison.png", dpi=170); plt.close(fig)


def fig_difficulty():
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
    for ax, s in zip(axs, STAGES):
        d = pd.read_csv(f"{R}/{s}_difficulty.csv", index_col=0)
        im = ax.imshow(d.values, vmin=1 / 3, vmax=1, cmap=SEQ, origin="lower", aspect="auto")
        ax.set_xticks(range(d.shape[1])); ax.set_xticklabels(d.columns)
        ax.set_yticks(range(d.shape[0])); ax.set_yticklabels([f"{v:g}" for v in d.index])
        for i in range(d.shape[0]):
            for j in range(d.shape[1]):
                v = d.values[i, j]; ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.7 else "#222")
        ax.set_title(STAGE_TITLES[s], fontsize=10); ax.set_xlabel("Shots")
    axs[0].set_ylabel("Noise strength per layer")
    fig.suptitle("Where noise identification is easy or hard (Random Forest accuracy, each cell scored by a model that never saw it)", fontsize=10)
    fig.tight_layout(); fig.savefig("figs/difficulty_maps.png", dpi=170); plt.close(fig)


def best_model(s):
    r = pd.read_csv(f"{R}/{s}_models.csv").groupby("model").test_macro_f1.mean()
    return r.idxmax()


def fig_confusion():
    fig, axs = plt.subplots(1, 4, figsize=(14, 4.4))
    for ax, s in zip(axs, STAGES):
        m = best_model(s); k = MODELS.index(m)
        cm = pd.read_csv(f"{R}/{s}_confusion_{k}.csv", index_col=0)
        ax.imshow(cm.values, vmin=0, vmax=1, cmap=SEQ)
        for i in range(3):
            for j in range(3):
                v = cm.values[i, j]; ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.5 else "#222", fontsize=9)
        short = ["Depol.", "Ampl.", "Phase"]
        ax.set_xticks(range(3)); ax.set_xticklabels(short, fontsize=8); ax.set_yticks(range(3)); ax.set_yticklabels(short, fontsize=8)
        ax.set_xlabel("Predicted"); ax.set_title(f"{STAGE_TITLES[s]}\n{m}", fontsize=9)
    axs[0].set_ylabel("True noise type")
    fig.suptitle("Confusion matrices (rows sum to 1; pooled test conditions from 5 splits)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig("figs/confusion_matrices.png", dpi=170); plt.close(fig)


def fig_ablation():
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
    for ax, s in zip(axs, STAGES):
        a = pd.read_csv(f"{R}/{s}_ablation.csv")
        ax.bar(range(len(a)), a.mean_macro_f1, yerr=a.sd_macro_f1, color="#257de0", width=0.6, capsize=3, error_kw=dict(lw=1, ecolor="#333"))
        for i, v in enumerate(a.mean_macro_f1): ax.text(i, v + 0.04, f"{v:.2f}", ha="center", fontsize=8)
        ax.set_xticks(range(len(a))); ax.set_xticklabels([x.replace(", ", ",\n") for x in a["subset"]], fontsize=7.5)
        ax.set_title(STAGE_TITLES[s], fontsize=10); ax.set_ylim(0, 1.1); clean(ax)
    axs[0].set_ylabel("Macro-F1 (Random Forest)")
    fig.suptitle("How many measurement settings are needed?", fontsize=10)
    fig.tight_layout(); fig.savefig("figs/ablation.png", dpi=170); plt.close(fig)


def fig_recall():
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
    mk = dict(zip(CLASSES, ["o", "s", "^"]))
    for ax, s in zip(axs, STAGES):
        d = pd.read_csv(f"{R}/{s}_recall_by_strength.csv", index_col=0)
        for c in CLASSES:
            ax.plot(d.index, d[c], color=NOISE_COLOR[c], marker=mk[c], lw=2, ms=5, label=LABEL[c])
        ax.axhline(1 / 3, color="#888", ls="--", lw=1)
        ax.set_title(STAGE_TITLES[s], fontsize=10); ax.set_xlabel("Noise strength per layer"); ax.set_ylim(0, 1.03); clean(ax)
    axs[0].set_ylabel("Share identified correctly")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Each noise type separately (all shot counts pooled)", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig("figs/recall_by_strength.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    fig_models(); fig_difficulty(); fig_confusion(); fig_ablation(); fig_recall()
