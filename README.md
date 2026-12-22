# Identifying Simulated Quantum Noise from Measurement Data

Directed Studies project, M.Eng. Applied Data Science, University of Victoria.
Supervisor: Dr. Ulrike Stege. Student: Arunkumar Krishnamoorthy (V01096197).

## Question

Can a classifier tell which simulated noise process (depolarizing, amplitude damping or
phase damping) acted on a quantum circuit, using only the circuit's measurement results?
Gaussian Naive Bayes, a Random Forest and a neural network (scikit-learn MLP) are compared on
four problems of growing size: a single qubit, 2-qubit Grover search, superdense coding and
3-qubit teleportation. Simulator: Qiskit Aer.

## Start here

Open `Data_and_Analysis_Notebook.ipynb` (an HTML copy is in `Data_and_Analysis_Notebook.html`).
It explains the noise and circuits, the data, the test protocol and the results.

## Files

| Path | What it is |
|---|---|
| `circuits.py` | The noise types, the circuits, and exact outcome probabilities from Aer |
| `make_data.py` | Builds the datasets in `data/` (21,000 rows per stage) |
| `analysis_lib.py`, `run_analysis.py` | Models, condition-grouped splits, ablation, difficulty maps; writes `results/` |
| `make_figures.py` | Draws the figures in `figs/` from `results/` |
| `test_circuits.py` | Checks that every circuit gives the right answer without noise |
| `build_notebook.py` | Builds the notebook |
| `sweeps/` | Earlier shot-based sweeps of circuit success against noise strength |
| `make_bloch.py`, `quantum_noise_demo.py` | Background Summary figures |
| `docs/Background_Summary.pdf` | The submitted Background Summary |

## Run it

```
pip install -r requirements.txt
python test_circuits.py        # noiseless checks
python make_data.py            # about 20 seconds
python run_analysis.py         # about 6 minutes on 2 CPU cores
python make_figures.py
jupyter notebook Data_and_Analysis_Notebook.ipynb
```

## Design in one paragraph

Noise acts on an idle step after every layer of a circuit; gates and readout are ideal.
Each stage has 3 noise types x 7 strengths x 5 shot counts x 200 repetitions. Features are the
outcome frequencies for every X/Y/Z measurement setting. Strength, shots, repetition and the hidden
circuit input are never given to the models. Models are tested on (strength, shots) conditions
they were not trained on: 21 conditions to train, 7 to validate, 7 to test, repeated for 5 random splits.
