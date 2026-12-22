"""Build the labelled datasets.

For each stage: 3 noise types x 7 strengths x 5 shot counts x 200 seeds = 21,000 rows.
Each row: finite-shot outcome frequencies for every measurement setting (the features) plus
the label (noise type) and bookkeeping columns (strength, shots, seed, nuisance).
strength, shots, seed and nuisance are never given to the models.
Nuisance = the input that is hidden from the classifier: marked item (Grover), message bits
(superdense coding), teleported state (teleportation). It is drawn at random for every row.
"""
import sys, time
import numpy as np
import pandas as pd
from circuits import *

STRENGTHS = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
SHOTS = [32, 64, 128, 256, 1024]
SEEDS = 200

STAGES = {
    "stage1_single_qubit": dict(nuis=[None], circuits=lambda: [stage1_circuit(p, b) for p in PREPS for b in BASES],
                                settings=["_"], names=STAGE1_SETTINGS, n=1),
    "stage2_grover": dict(nuis=GROVER_ITEMS, circuits=lambda: [grover_circuit(m) for m in GROVER_ITEMS],
                          settings=basis_settings(2), n=2),
    "stage2_superdense": dict(nuis=SUPERDENSE_MSGS, circuits=lambda: [superdense_circuit(m) for m in SUPERDENSE_MSGS],
                              settings=basis_settings(2), n=2),
    "stage3_teleportation": dict(nuis=TELEPORT_STATES, circuits=lambda: [teleport_circuit(s) for s in TELEPORT_STATES],
                                 settings=basis_settings(3), n=3),
}


def build(stage, seed0=2026):
    cfg = STAGES[stage]
    rng = np.random.default_rng(seed0)
    n = cfg["n"]
    rows = []
    if stage == "stage1_single_qubit":
        # 12 independent settings (preparation, basis); feature = fraction of 1 outcomes
        feat_names = [f"f_{s}" for s in STAGE1_SETTINGS]
    else:
        feat_names = [f"f_{s}_{format(o, f'0{n}b')}" for s in cfg["settings"] for o in range(2 ** n)]
    for kind in NOISE_TYPES:
        for strength in STRENGTHS:
            if stage == "stage1_single_qubit":
                P = probability_table(kind, strength, cfg["circuits"](), ["_"])[:, 0, :]   # [12, 2]
                P = P[None, :, :]                                                              # [1, 12, 2]
            else:
                P = probability_table(kind, strength, cfg["circuits"](), cfg["settings"])      # [nuis, settings, 2^n]
            P = np.clip(P, 0, None); P = P / P.sum(axis=2, keepdims=True)
            for shots in SHOTS:
                for seed in range(SEEDS):
                    ni = int(rng.integers(len(cfg["nuis"])))
                    p = P[ni]
                    if stage == "stage1_single_qubit":
                        feats = rng.binomial(shots, p[:, 1]) / shots
                    else:
                        feats = np.concatenate([rng.multinomial(shots, ps) / shots for ps in p])
                    rows.append([kind, strength, shots, seed, cfg["nuis"][ni]] + list(np.round(feats, 5)))
    df = pd.DataFrame(rows, columns=["noise", "strength", "shots", "seed", "nuisance"] + feat_names)
    return df


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    for stage in (sys.argv[1:] or STAGES):
        t = time.time()
        df = build(stage)
        df.to_csv(f"data/{stage}.csv.gz", index=False)
        print(stage, df.shape, f"{time.time()-t:.0f}s", flush=True)
