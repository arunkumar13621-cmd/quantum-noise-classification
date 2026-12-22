import csv
from noisy_circuits import *
S = [0, 0.05, 0.1, 0.2, 0.3, 0.4]
rows = []
for kind in NOISE:
    for s in S:
        g = {m: grover_success(kind, s, m, shots=20000, seed=3) for m in ["00", "01", "10", "11"]}
        t0 = teleport_fidelity(kind, s, 20000, 3, 0.0, 0.0)          # send |0>
        t1 = teleport_fidelity(kind, s, 20000, 3, np.pi, 0.0)        # send |1>
        rows.append(dict(noise=kind, strength=s, **{f"grover_{m}": v for m, v in g.items()}, tele_0=t0, tele_1=t1))
        print({k: (round(v, 3) if not isinstance(v, str) else v) for k, v in rows[-1].items()}, flush=True)
with open("asymmetry_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
