import csv
from noisy_circuits import *
strengths = [0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
rows = []
for kind in NOISE:
    for s in strengths:
        rows.append(dict(noise=kind, strength=s,
                         grover=grover_success(kind, s),
                         teleport=teleport_fidelity(kind, s),
                         superdense=superdense_success(kind, s)))
        print(rows[-1], flush=True)
with open("sweep_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
