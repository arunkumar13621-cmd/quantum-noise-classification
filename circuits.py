"""Circuits and simulated noise for the quantum-noise classification project.

Noise is applied on an idle ("id") gate after every layer of a circuit. Gates, state
preparation and readout are ideal. 'strength' is the per-layer noise parameter.

Exact outcome probabilities come from Qiskit Aer's density-matrix simulator. Finite-shot
data is then drawn from those probabilities (see make_data.py), which is the same as
running the circuit many times with a fixed number of shots.
"""
import itertools
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (NoiseModel, depolarizing_error,
                              amplitude_damping_error, phase_damping_error)

NOISE_TYPES = ["depolarizing", "amplitude_damping", "phase_damping"]


def noise_error(kind, p):
    if kind == "depolarizing":
        return depolarizing_error(p, 1)
    if kind == "amplitude_damping":          # |1> decays to |0>
        return amplitude_damping_error(p)
    if kind == "phase_damping":
        return phase_damping_error(p)
    raise ValueError(kind)


def noise_model(kind, strength):
    nm = NoiseModel()
    if strength > 0:
        nm.add_all_qubit_quantum_error(noise_error(kind, strength), ["id"])
    return nm


def layer(qc):
    """Idle step: one id gate on every qubit. This is where the noise acts."""
    qc.barrier()
    for q in range(qc.num_qubits):
        qc.id(q)
    qc.barrier()


# ---------------- Stage 1: one qubit ----------------
PREPS = ["0", "1", "+", "+i"]
BASES = ["Z", "X", "Y"]
STAGE1_SETTINGS = [f"{p}_{b}" for p in PREPS for b in BASES]


def prepare(qc, q, state):
    if state == "1": qc.x(q)
    elif state == "+": qc.h(q)
    elif state == "-": qc.x(q); qc.h(q)
    elif state == "+i": qc.h(q); qc.s(q)
    elif state == "-i": qc.h(q); qc.sdg(q)
    elif state != "0": raise ValueError(state)


def rotate_to_basis(qc, q, basis):
    if basis == "X": qc.h(q)
    elif basis == "Y": qc.sdg(q); qc.h(q)
    elif basis != "Z": raise ValueError(basis)


def stage1_circuit(prep, basis):
    qc = QuantumCircuit(1)
    prepare(qc, 0, prep)
    layer(qc)
    rotate_to_basis(qc, 0, basis)
    return qc


# ---------------- Stage 2: two qubits ----------------
GROVER_ITEMS = ["00", "01", "10", "11"]          # bitstring q1 q0 (Qiskit order)
SUPERDENSE_MSGS = ["00", "01", "10", "11"]        # message bits b1 b0


def grover_circuit(marked):
    """2-qubit Grover search for one marked item; one iteration is exact for 4 items."""
    qc = QuantumCircuit(2)
    qc.h([0, 1]); layer(qc)
    flips = [i for i, b in enumerate(reversed(marked)) if b == "0"]
    for i in flips: qc.x(i)
    qc.cz(0, 1)
    for i in flips: qc.x(i)
    layer(qc)
    qc.h([0, 1]); qc.x([0, 1]); qc.cz(0, 1); qc.x([0, 1]); qc.h([0, 1]); layer(qc)
    return qc


def superdense_circuit(msg):
    b1, b0 = int(msg[0]), int(msg[1])
    qc = QuantumCircuit(2)
    qc.h(0); qc.cx(0, 1); layer(qc)               # shared Bell pair
    if b0: qc.x(0)
    if b1: qc.z(0)
    layer(qc)                                      # Alice encodes on q0 and sends it
    qc.cx(0, 1); qc.h(0); layer(qc)                # Bob decodes
    return qc


# ---------------- Stage 3: three qubits ----------------
TELEPORT_STATES = ["0", "1", "+", "-", "+i", "-i"]


def teleport_circuit(state):
    """Teleport |state> from q0 to q2 with deferred measurement (controlled corrections)."""
    qc = QuantumCircuit(3)
    prepare(qc, 0, state)
    qc.h(1); qc.cx(1, 2)                           # Bell pair q1-q2
    layer(qc)
    qc.cx(0, 1); qc.h(0)                           # Bell-basis change on q0, q1
    layer(qc)
    qc.cx(1, 2); qc.cz(0, 2)                       # corrections
    layer(qc)
    return qc


def basis_settings(n):
    """All X/Y/Z choices, one letter per qubit (q0 first), e.g. 'ZX' = q0 in Z, q1 in X."""
    return ["".join(t) for t in itertools.product("XYZ", repeat=n)]


# ---------------- exact probabilities ----------------
def probability_table(kind, strength, base_circuits, settings):
    """Array [n_circuits, n_settings, 2**n] of exact outcome probabilities (Aer density matrix).

    Index of the last axis: integer whose bit i is qubit i's outcome."""
    sim = AerSimulator(method="density_matrix", noise_model=noise_model(kind, strength))
    jobs = []
    for qc in base_circuits:
        for s in settings:
            c = qc.copy()
            if qc.num_qubits == 1:
                pass                                    # stage 1 already rotated
            else:
                for q, b in enumerate(s):
                    rotate_to_basis(c, q, b)
            c.save_probabilities(label="p")
            jobs.append(c)
    res = sim.run(transpile(jobs, sim, optimization_level=0)).result()
    out = np.array([res.data(i)["p"] for i in range(len(jobs))])
    return out.reshape(len(base_circuits), len(settings), -1)
