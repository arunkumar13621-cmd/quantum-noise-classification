import numpy as np
from noisy_circuits import *
print("Grover, noiseless, every marked item:")
for m in ["00", "01", "10", "11"]:
    print(" ", m, grover_success("depolarizing", 0, m, shots=4000))
print("Teleportation fidelity, noiseless, several states:")
rng = np.random.default_rng(0)
for _ in range(5):
    t, p = np.arccos(rng.uniform(-1, 1)), rng.uniform(0, 2*np.pi)
    print("  theta=%.2f phi=%.2f  F=%.3f" % (t, p, teleport_fidelity("depolarizing", 0, 20000, 2, t, p)))
print("Superdense coding, noiseless:", superdense_success("depolarizing", 0))
