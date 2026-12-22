import csv, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows = list(csv.DictReader(open("sweep_results.csv")))
C = {"depolarizing": "#257de0", "amplitude damping": "#f47230", "phase damping": "#00b894"}
M = {"depolarizing": "o", "amplitude damping": "s", "phase damping": "^"}
panels = [("grover", "2-qubit Grover search", "Probability of finding the marked item", 0.25, "random guess (0.25)"),
          ("teleport", "Teleportation", "Fidelity of the received state", 0.5, "maximally mixed (0.5)"),
          ("superdense", "Superdense coding", "Probability both bits decoded correctly", 0.25, "random guess (0.25)")]
fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), sharex=True)
for ax, (key, title, ylab, base, blabel) in zip(axs, panels):
    for kind in C:
        d = [r for r in rows if r["noise"] == kind]
        ax.plot([float(r["strength"]) for r in d], [min(1.0, float(r[key])) for r in d],
                color=C[kind], marker=M[kind], lw=2, ms=6, label=kind)
    ax.axhline(base, color="#888", ls="--", lw=1)
    ax.text(0.005, base + 0.012, blabel, ha="left", va="bottom", fontsize=8, color="#555")
    ax.set_title(title, fontsize=11); ax.set_ylabel(ylab, fontsize=9)
    ax.set_xlabel("Noise strength per layer"); ax.set_ylim(0.15, 1.03)
    ax.grid(alpha=.25); ax.spines[["top", "right"]].set_visible(False)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=10)
fig.suptitle("How each noise type degrades the 2- and 3-qubit circuits (20,000 shots per point; noise on an idle gate after each layer)", fontsize=10)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig("noisy_circuits.png", dpi=170)
