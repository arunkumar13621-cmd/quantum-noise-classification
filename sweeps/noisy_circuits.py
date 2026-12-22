"""2-qubit Grover search, teleportation and superdense coding under simulated noise.

Noise is applied on an idle ("id") gate after each layer of the circuit; all other
gates and the readout are ideal. "Strength" is the per-layer noise parameter.
Teleportation uses deferred measurement (controlled corrections), so everything
runs as one circuit.
"""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (NoiseModel, depolarizing_error,
                              amplitude_damping_error, phase_damping_error)

NOISE = {"depolarizing": lambda p: depolarizing_error(p, 1),
         "amplitude damping": lambda p: amplitude_damping_error(p),   # |1> decays to |0>
         "phase damping": lambda p: phase_damping_error(p)}


def noise_model(kind, strength):
    nm = NoiseModel()
    if strength > 0:
        nm.add_all_qubit_quantum_error(NOISE[kind](strength), ["id"])
    return nm


def layer(qc):
    """Idle step: one id gate on every qubit (this is where noise acts)."""
    qc.barrier()
    for q in range(qc.num_qubits):
        qc.id(q)
    qc.barrier()


def run(qc, kind, strength, shots, seed):
    sim = AerSimulator(noise_model=noise_model(kind, strength), seed_simulator=seed)
    t = transpile(qc, sim, optimization_level=0)
    return sim.run(t, shots=shots).result().get_counts()


# ---------- 2-qubit Grover ----------
def grover(marked="11"):
    """Marked item as a bitstring 'q1q0' (Qiskit order). One iteration is exact for 4 items."""
    qc = QuantumCircuit(2, 2)
    qc.h([0, 1]); layer(qc)
    flips = [i for i, b in enumerate(reversed(marked)) if b == "0"]
    for i in flips: qc.x(i)
    qc.cz(0, 1)
    for i in flips: qc.x(i)
    layer(qc)
    qc.h([0, 1]); qc.x([0, 1]); qc.cz(0, 1); qc.x([0, 1]); qc.h([0, 1]); layer(qc)
    qc.measure([0, 1], [0, 1])
    return qc


def grover_success(kind, strength, marked="11", shots=20000, seed=1):
    c = run(grover(marked), kind, strength, shots, seed)
    return c.get(marked, 0) / shots


# ---------- Teleportation ----------
THETA, PHI = np.pi / 3, np.pi / 4
BLOCH = np.array([np.sin(THETA) * np.cos(PHI), np.sin(THETA) * np.sin(PHI), np.cos(THETA)])


def teleport(basis, theta=THETA, phi=PHI):
    """Send |psi> = cos(t/2)|0> + e^{i p} sin(t/2)|1> from q0 to q2; measure q2 in X, Y or Z."""
    qc = QuantumCircuit(3, 1)
    qc.ry(theta, 0); qc.rz(phi, 0)          # state to send
    qc.h(1); qc.cx(1, 2)                    # Bell pair q1-q2
    layer(qc)
    qc.cx(0, 1); qc.h(0)                    # Bell-basis change on q0, q1
    layer(qc)
    qc.cx(1, 2); qc.cz(0, 2)                # corrections (deferred measurement)
    layer(qc)
    if basis == "X": qc.h(2)
    if basis == "Y": qc.sdg(2); qc.h(2)
    qc.measure(2, 0)
    return qc


def teleport_fidelity(kind, strength, shots=20000, seed=1, theta=THETA, phi=PHI):
    bloch = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
    r = []
    for b in "XYZ":
        c = run(teleport(b, theta, phi), kind, strength, shots, seed)
        r.append(1 - 2 * c.get("1", 0) / shots)
    return (1 + float(np.dot(bloch, r))) / 2


# ---------- Superdense coding ----------
def superdense(b1, b0):
    qc = QuantumCircuit(2, 2)
    qc.h(0); qc.cx(0, 1); layer(qc)         # shared Bell pair
    if b0: qc.x(0)
    if b1: qc.z(0)
    layer(qc)                               # Alice encodes on q0, sends it
    qc.cx(0, 1); qc.h(0); layer(qc)         # Bob decodes
    qc.measure(0, 0); qc.measure(1, 1)      # c0 = b1, c1 = b0
    return qc


def superdense_success(kind, strength, shots=10000, seed=1):
    ok = 0
    for b1 in (0, 1):
        for b0 in (0, 1):
            c = run(superdense(b1, b0), kind, strength, shots, seed)
            ok += c.get(f"{b0}{b1}", 0) / shots   # string is c1 c0
    return ok / 4
