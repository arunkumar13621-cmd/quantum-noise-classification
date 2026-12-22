import numpy as np
from circuits import *
# Noiseless correctness
P = probability_table("depolarizing", 0, [grover_circuit(m) for m in GROVER_ITEMS], ["ZZ"])
for m, row in zip(GROVER_ITEMS, P[:, 0]):
    print("Grover", m, "P(marked) =", round(row[int(m, 2)], 6))   # index = int of bitstring q1q0
P = probability_table("depolarizing", 0, [superdense_circuit(m) for m in SUPERDENSE_MSGS], ["ZZ"])
for m, row in zip(SUPERDENSE_MSGS, P[:, 0]):
    k = int(np.argmax(row)); print("Superdense", m, "decoded index", k, "bits q1q0 =", format(k, "02b"), "P =", round(row[k], 6))
# Teleportation: q2 Bloch component along the sent state's axis
axes = {"0": ("Z", 1), "1": ("Z", -1), "+": ("X", 1), "-": ("X", -1), "+i": ("Y", 1), "-i": ("Y", -1)}
sett = basis_settings(3)
P = probability_table("depolarizing", 0, [teleport_circuit(s) for s in TELEPORT_STATES], sett)
for s, tab in zip(TELEPORT_STATES, P):
    b, sign = axes[s]
    vals = []
    for name, p in zip(sett, tab):
        if name[2] == b and name[:2] == "ZZ":                 # q0,q1 measured in Z, q2 in axis basis
            p1 = sum(p[i] for i in range(8) if (i >> 2) & 1)
            vals.append(1 - 2 * p1)
    print("Teleport", s, "expected sign", sign, "measured <sigma>", np.round(vals, 4))
# Stage 1 sanity: |0> measured in Z has P(1)=0
P = probability_table("depolarizing", 0, [stage1_circuit(p, b) for p in PREPS for b in BASES], ["_"])
print("stage1 shape", P.shape, "P(1) for prep0/Z", P[0, 0, 1], "prep1/Z", P[3, 0, 1])
# Cross-check against the earlier shot-based sweep: Grover item 11, strength 0.1
for k in NOISE_TYPES:
    P = probability_table(k, 0.1, [grover_circuit("11")], ["ZZ"])
    print(k, "Grover 11 at 0.1: P(marked) =", round(P[0, 0, 3], 4))
