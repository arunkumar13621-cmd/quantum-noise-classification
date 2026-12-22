import csv, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = list(csv.DictReader(open("asymmetry_results.csv")))
def get(kind, col): 
    d = [r for r in R if r["noise"] == kind]
    return [float(r["strength"]) for r in d], [float(r[col]) for r in d]
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
ax = axs[0]
x, y = get("amplitude damping", "grover_00"); ax.plot(x, y, color="#257de0", marker="o", lw=2, label="marked item 00")
x, a = get("amplitude damping", "grover_01"); _, b = get("amplitude damping", "grover_10")
ax.plot(x, [(p+q)/2 for p, q in zip(a, b)], color="#f47230", marker="s", lw=2, label="marked item 01 or 10")
x, y = get("amplitude damping", "grover_11"); ax.plot(x, y, color="#00b894", marker="^", lw=2, label="marked item 11")
x, y = get("depolarizing", "grover_11"); ax.plot(x, y, color="#777", ls="--", lw=1.5, label="depolarizing (any item)")
ax.axhline(0.25, color="#bbb", lw=1, ls=":")
ax.set_title("Grover under amplitude damping depends on the marked item", fontsize=10)
ax.set_ylabel("Probability of finding the marked item")
ax = axs[1]
x, y = get("amplitude damping", "tele_0"); ax.plot(x, y, color="#257de0", marker="o", lw=2, label="send |0>")
x, y = get("amplitude damping", "tele_1"); ax.plot(x, y, color="#f47230", marker="s", lw=2, label="send |1>")
x, y = get("depolarizing", "tele_0"); ax.plot(x, y, color="#777", ls="--", lw=1.5, label="depolarizing (either state)")
ax.axhline(0.5, color="#bbb", lw=1, ls=":")
ax.set_title("Teleportation under amplitude damping depends on the state", fontsize=10)
ax.set_ylabel("Fidelity of the received state")
for ax in axs:
    ax.set_xlabel("Noise strength per layer"); ax.set_ylim(0.15, 1.03)
    ax.grid(alpha=.25); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8, loc="lower left")
fig.tight_layout(); fig.savefig("asymmetry.png", dpi=170)
