"""Baseline submission for quantum_circuit_compilation.

A literal-adjacency peephole, run to a fixpoint. Two rewrites, both standard: a gate
immediately followed by its inverse on the same wires disappears, and a maximal run of
consecutive one-qubit gates on the same qubit is replaced by the shortest word with the
same action, so `T T` becomes `S` and `H Z H` becomes `X`.

It is a working, scoring submission and a starting point -- not a strong one. It can only
cancel what is already adjacent, and the instances are built by sliding the redundancy
apart.

Copy this file, beat it locally against the fixture, then submit.

observation:
    num_qubits  int                     how many wires
    circuit     list[[gate, a, b]]      the circuit you are given, applied left to right

Gate ids: 0 H, 1 S, 2 Sdg, 3 T, 4 Tdg, 5 X, 6 Y, 7 Z, 8 CX (a = control, b = target). For
a one-qubit gate put its wire in both a and b.

Return any circuit over the same gate set whose unitary matches the one you were given, up
to global phase. The target unitary is exactly what the given circuit computes, so you can
form it yourself and check your own answer before returning it. The referee checks the
match to 1e-8 and scores the gate count; fewer gates wins, and the score is the
reference's gate count over yours. A circuit that does not match scores zero for that
task, as does one longer than four times the one you were given.

Where the gains are:
  * Commutative cancellation. Slide each gate forward through everything it provably
    commutes with -- gates on disjoint wires, a diagonal gate on a CX's control, X on a
    CX's target -- and cancel or merge it where it meets its partner. Real compilers do
    this; Qiskit calls it commutative cancellation. It is also what the reference does,
    so it is the bar rather than the prize.
  * Template rewrites. Some redundancy is a *pattern* of several gates at once that no
    pairwise rule can see, and recognising one collapses it in a single step. Worth
    looking at what five gates around a CX can be.
  * Both of the above are fixpoint iterations: neither gets better with more time. More
    compute is not what is missing here.
"""

from __future__ import annotations

import math

import numpy as np

H, S, SDG, T, TDG, X, Y, Z, CX = range(9)
SINGLE = (H, S, SDG, T, TDG, X, Y, Z)
INVERSE = {H: H, S: SDG, SDG: S, T: TDG, TDG: T, X: X, Y: Y, Z: Z, CX: CX}

_R = 1.0 / math.sqrt(2.0)
MATRICES = {
    H: np.array([[_R, _R], [_R, -_R]], dtype=np.complex128),
    S: np.array([[1, 0], [0, 1j]], dtype=np.complex128),
    SDG: np.array([[1, 0], [0, -1j]], dtype=np.complex128),
    T: np.array([[1, 0], [0, np.exp(1j * math.pi / 4)]], dtype=np.complex128),
    TDG: np.array([[1, 0], [0, np.exp(-1j * math.pi / 4)]], dtype=np.complex128),
    X: np.array([[0, 1], [1, 0]], dtype=np.complex128),
    Y: np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    Z: np.array([[1, 0], [0, -1]], dtype=np.complex128),
}


def _phase_key(matrix: np.ndarray) -> tuple:
    flat = matrix.reshape(-1)
    pivot = int(np.argmax(np.abs(flat)))
    return tuple(np.round(flat * (abs(flat[pivot]) / flat[pivot]), 6).tolist())


def _build_word_table(max_length: int = 3) -> dict:
    table = {_phase_key(np.eye(2, dtype=np.complex128)): ()}
    frontier = [((), np.eye(2, dtype=np.complex128))]
    for _ in range(max_length):
        nxt = []
        for word, matrix in frontier:
            for gate in SINGLE:
                grown = MATRICES[gate] @ matrix
                key = _phase_key(grown)
                if key not in table:
                    table[key] = word + (gate,)
                    nxt.append((word + (gate,), grown))
        frontier = nxt
    return table


WORD_TABLE = _build_word_table()


def _resynthesise(run: list[int]) -> list[int] | None:
    matrix = np.eye(2, dtype=np.complex128)
    for gate in run:
        matrix = MATRICES[gate] @ matrix
    word = WORD_TABLE.get(_phase_key(matrix))
    return list(word) if word is not None else None


def _cancels(first: list[int], second: list[int]) -> bool:
    if int(second[0]) != INVERSE.get(int(first[0]), -1):
        return False
    if int(first[0]) == CX:
        return int(first[1]) == int(second[1]) and int(first[2]) == int(second[2])
    return int(second[0]) != CX and int(first[1]) == int(second[1])


def solve(observation: dict) -> list[list[int]]:
    """Literal-adjacency peephole, run to a fixpoint."""
    gates = [[int(v) for v in row] for row in observation["circuit"]]

    for _ in range(64):
        changed = False

        collapsed: list[list[int]] = []
        for row in gates:
            if collapsed and _cancels(collapsed[-1], row):
                collapsed.pop()
                changed = True
                continue
            collapsed.append(row)
        gates = collapsed

        rebuilt: list[list[int]] = []
        index = 0
        while index < len(gates):
            if gates[index][0] == CX:
                rebuilt.append(gates[index])
                index += 1
                continue
            qubit = gates[index][1]
            end = index
            while end < len(gates) and gates[end][0] != CX and gates[end][1] == qubit:
                end += 1
            run = [gates[position][0] for position in range(index, end)]
            shortest = _resynthesise(run) if len(run) > 1 else None
            if shortest is not None and len(shortest) < len(run):
                changed = True
                rebuilt.extend([gate, qubit, qubit] for gate in shortest)
            else:
                rebuilt.extend(gates[index:end])
            index = end
        gates = rebuilt

        if not changed:
            break

    # The referee rejects an empty circuit, and a circuit that cancelled to nothing is
    # equivalent to the identity: return a gate and its inverse rather than nothing.
    return gates if gates else [[H, 0, 0], [H, 0, 0]]
