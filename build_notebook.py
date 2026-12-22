import nbformat as nbf
nb = nbf.v4.new_notebook()
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s))

md("""# Data and Analysis Notebook
**Identifying Simulated Quantum Noise from Measurement Data: A Comparison of Classical Machine Learning and Deep Neural Networks**

Arunkumar Krishnamoorthy (V01096197) · Directed Studies · Supervisor: Dr. Ulrike Stege

**Question.** Can a classifier tell which noise process (depolarizing, amplitude damping or phase damping) acted on a quantum circuit, using only the circuit's measurement results? Do the classifiers differ, and how does the answer change as the circuits grow from one to three qubits?

**Layout of this notebook**
1. The noise and the circuits
2. The data
3. How the models are tested
4. Results
5. What the results say, and their limits""")

md("## 1. The noise and the circuits")
md("""Three noise types are added in Qiskit Aer. Each acts on one qubit at a time, on an idle step placed after every layer of the circuit. Gates, state preparation and readout are ideal. *Strength* is the noise parameter of one idle step.

| Noise | What it does to one qubit | Unital? |
|---|---|---|
| Depolarizing | with probability λ replaces the qubit with the maximally mixed state | yes |
| Amplitude damping | |1> decays to |0> with probability γ | no (it pulls toward |0>) |
| Phase damping | removes the phase between |0> and |1> with strength λ | yes |

The circuits, in order of size:

| Stage | Circuit | Qubits | Hidden from the classifier | Measurement settings |
|---|---|---|---|---|
| 1 | Single-qubit probe (4 prepared states × 3 bases) | 1 | nothing | 12 |
| 2 | 2-qubit Grover search | 2 | which of the 4 items is marked | 9 (X, Y or Z on each qubit) |
| 2 | Superdense coding | 2 | the 2 message bits | 9 |
| 3 | Teleportation | 3 | which of 6 states is sent | 27 |""")
code("""import numpy as np, pandas as pd
from IPython.display import Image, display
from circuits import *
pd.set_option("display.precision", 3)

print("Grover, marked item 11:"); print(grover_circuit("11").draw(fold=120))
print("Teleportation of |+>:"); print(teleport_circuit("+").draw(fold=120))""")
md("**Check that the circuits are correct without noise.** Each circuit must give the right answer when the noise strength is 0.")
code("""# Grover: probability of the marked item for all four items (should be 1)
P = probability_table("depolarizing", 0, [grover_circuit(m) for m in GROVER_ITEMS], ["ZZ"])
print("Grover  P(marked):", [round(float(P[i, 0, int(m, 2)]), 6) for i, m in enumerate(GROVER_ITEMS)])

# Superdense coding: the most likely outcome must be the message (P = 1)
P = probability_table("depolarizing", 0, [superdense_circuit(m) for m in SUPERDENSE_MSGS], ["ZZ"])
print("Superdense  max probability:", [round(float(P[i, 0].max()), 6) for i in range(4)])

# Teleportation: qubit 2 must come out as the state that was sent
axis = {"0": ("Z", 1), "1": ("Z", -1), "+": ("X", 1), "-": ("X", -1), "+i": ("Y", 1), "-i": ("Y", -1)}
sett = basis_settings(3)
P = probability_table("depolarizing", 0, [teleport_circuit(s) for s in TELEPORT_STATES], sett)
for s, tab in zip(TELEPORT_STATES, P):
    b, sign = axis[s]
    name = "ZZ" + b
    p = tab[sett.index(name)]
    p1 = sum(p[i] for i in range(8) if (i >> 2) & 1)
    print(f"Teleport |{s}>: <sigma_{b}> = {1 - 2*p1:+.3f}  (expected {sign:+d})")""")
md("""**What the noise does to the circuits** (success probability of one circuit against noise strength, from an earlier sweep with 20,000 shots per point). Phase damping is the mildest. Amplitude damping pulls toward |0>, so some inputs survive better than others; depolarizing noise treats all inputs alike.""")
code("""display(Image("figs/noisy_circuits.png")); display(Image("figs/asymmetry.png"))""")

md("## 2. The data")
md("""For each stage the dataset has **3 noise types × 7 strengths × 5 shot counts × 200 repetitions = 21,000 rows**.

- Strengths: 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4. Shot counts: 32, 64, 128, 256, 1024.
- Exact outcome probabilities come from Aer's density-matrix simulator. The finite-shot data for each row is drawn from those probabilities, which is the same as running the circuit with that number of shots.
- **Features** are the outcome frequencies for every measurement setting: for stage 1, the fraction of 1 outcomes in each of the 12 settings; for the 2-qubit circuits, the 4 joint outcome frequencies in each of 9 settings (36 features); for teleportation, the 8 joint outcome frequencies in each of 27 settings (216 features).
- **Label:** the noise type.
- Strength, shots, repetition number and the hidden input (marked item, message, teleported state) are stored but are **never given to the models**. The hidden input is drawn at random for every row.""")
code("""data = {s: pd.read_csv(f"data/{s}.csv.gz") for s in ["stage1_single_qubit", "stage2_grover", "stage2_superdense", "stage3_teleportation"]}
for s, d in data.items():
    print(s, d.shape, "features:", len([c for c in d if c.startswith('f_')]))
data["stage2_grover"].iloc[:5, :12]""")
code("""d = data["stage2_grover"]
print(d.groupby("noise").size().to_string(), "\\n")
print("Rows per (strength, shots) cell:", d.groupby(["strength", "shots"]).size().unique())
print("Hidden marked item, share of rows:"); print(d["nuisance"].value_counts(normalize=True).round(3).to_string())""")

md("## 3. How the models are tested")
md("""- **Models.** Gaussian Naive Bayes; Random Forest (200 trees); a neural network (scikit-learn multilayer perceptron with three hidden layers of 64, 32 and 16 units, early stopping).
- **Split by condition, not by row.** The 35 (strength, shots) conditions are shuffled and split into 21 for training, 7 for validation and 7 for testing. Every row of a condition stays on one side, so a model is always tested on noise strengths and shot counts combined in a way it has not seen. This is repeated for 5 random splits.
- **No leakage.** Features are scaled using the training conditions only. Hyperparameters are chosen on the validation conditions (Random Forest: minimum leaf size 1 or 5; neural network: weight penalty 1e-4 or 1e-2). The test conditions are scored once.
- **Scores.** Macro-F1 (the average F1 of the three noise types) and accuracy. Guessing gives about 0.33.
- **Difficulty map.** A Random Forest is trained on the other conditions and scored on each held-out condition (5-fold, grouped by condition).
- **Ablation.** A Random Forest is trained on fewer measurement settings to see how many are needed.""")
code("""print(open("analysis_lib.py").read().split("def run_stage")[0][-2600:])""")

md("## 4. Results")
md("### 4.1 Model comparison (macro-F1 on unseen conditions, mean ± sd over 5 splits)")
code("""from analysis_lib import STAGES, STAGE_TITLES, MODELS
rows = []
for s in STAGES:
    r = pd.read_csv(f"results/{s}_models.csv")
    for m in MODELS:
        x = r[r.model == m]
        rows.append(dict(stage=STAGE_TITLES[s], model=m,
                         macro_f1=f"{x.test_macro_f1.mean():.3f} ± {x.test_macro_f1.std():.3f}",
                         accuracy=f"{x.test_accuracy.mean():.3f} ± {x.test_accuracy.std():.3f}"))
table = pd.DataFrame(rows).pivot(index="stage", columns="model", values="macro_f1").loc[[STAGE_TITLES[s] for s in STAGES], MODELS]
table""")
code("""display(Image("figs/model_comparison.png"))""")
md("### 4.2 Where identification is easy or hard")
code("""display(Image("figs/difficulty_maps.png"))""")
code("""display(Image("figs/recall_by_strength.png"))""")
md("### 4.3 What gets confused with what")
code("""display(Image("figs/confusion_matrices.png"))""")
md("### 4.4 How many measurement settings are needed")
code("""abl = pd.concat([pd.read_csv(f"results/{s}_ablation.csv").assign(stage=STAGE_TITLES[s]) for s in STAGES])
abl["macro_f1"] = abl.mean_macro_f1.round(3).astype(str) + " ± " + abl.sd_macro_f1.round(3).astype(str)
abl[["stage", "subset", "n_features", "macro_f1"]].reset_index(drop=True)""")
code("""display(Image("figs/ablation.png"))""")
md("### 4.5 A live run (so the code can be checked)\nOne split on the single-qubit data, trained here rather than read from the saved results.")
code("""from analysis_lib import *
df = data["stage1_single_qubit"]
res, _ = evaluate(df, feature_cols(df), n_splits=1, seed=0)
res[["model", "param", "val_macro_f1", "test_macro_f1", "test_accuracy"]]""")

md("## 5. What the results say, and their limits")
md("""**What the data supports**

1. **A single measurement setting is not enough, but a few are.** For the single qubit, one setting scores 0.53 macro-F1 and four Z-basis settings score 0.94, about the same as all 12 (0.95). The reason is that noise type and strength are both unknown, so one number cannot separate them.
2. **Weak noise with few shots is the hard region.** At strength 0.02 and 32 shots the single-qubit Random Forest gets 0.57 accuracy and Grover gets 0.46. With 1024 shots, nearly everything is identified correctly.
3. **Larger circuits are not automatically harder.** The 3-qubit teleportation data is the easiest to classify with the neural network (0.97 macro-F1), which may be because it provides 27 measurement settings. Grover is the hardest (0.75 at best), likely because the marked item changes the data and is hidden from the classifier; I have not tested either explanation.
4. **The neural network pulls ahead as the feature count grows.** On teleportation (216 features) it beats Random Forest (0.97 vs 0.94) and Gaussian Naive Bayes (0.74). On the smaller problems Random Forest is as good or better (Grover 0.75 vs 0.74, which is well inside the split-to-split spread; superdense coding 0.94 vs 0.91). Gaussian Naive Bayes is the weakest on every multi-qubit dataset; the Gaussian assumption is a poor fit for outcome frequencies that sit near 0, 0.5 or 1 and are correlated across settings, though I have not tested that explanation directly.
5. **More settings help in every multi-qubit stage.** Random Forest macro-F1 rises from ZZ only to all 9 settings (Grover 0.65 → 0.75, superdense coding 0.86 → 0.94) and from ZZZ only to all 27 (teleportation 0.67 → 0.94).
6. **Strong noise is not always easier.** For Grover at strength 0.4, 30% of phase-damping rows are labelled depolarizing (0.46 correct at 32 shots, 0.99 at 1024 shots). At the weakest strength (0.02) the confusion runs the other way: 45% of depolarizing rows are labelled phase damping. I have not investigated why.

**Limits**

- Everything is simulated. Noise is applied only on idle steps; gates and readout are ideal, and only one noise type acts in each sample.
- The grid has 7 strengths and 5 shot counts, and the split-to-split spread is large for some stages (up to ± 0.10), so small differences between models should not be over-read.
- Hyperparameters were chosen from two values per model, and the "deep" network is a small scikit-learn multilayer perceptron, not a large deep-learning model.
- Results are for these three noise types and these circuits. Whether they carry over to real hardware noise is untested.""")
nbf.write(nb, "Data_and_Analysis_Notebook.ipynb")
