"""Starter submission for `quantum_circuit_compilation`.

Copy this file, improve `solve`, submit it. The referee imports your file and calls
`solve(instance)` once per instance, so the module must define a callable named `solve`.

What you get:

    instance.num_qubits     3, 4 or 5
    instance.circuit        (L, 3) int64 — a circuit that already implements the target
    instance.target         (2**q, 2**q) complex128 — the unitary you must reproduce
    instance.planted_length length of the circuit the instance was grown from, which is
                            an upper bound on the optimum (not necessarily tight)

Each row of a circuit is `(gate, qubit_a, qubit_b)`:

    0 H    1 S    2 Sdg    3 T    4 Tdg    5 X    6 Y    7 Z    8 CX

For `CX`, column 1 is the control and column 2 the target, and they must differ. For the
one-qubit gates only column 1 is read; set column 2 to the same value.

What you return: a 2-D integer array of shape `(L, 3)` over that gate set, implementing
the target unitary **up to global phase**, to a tolerance of 1e-8 on every entry. A
global phase is unobservable so it is forgiven; nothing else is. Your circuit may be at
most four times the length of the one you were given.

**Your score is the number of gates. Lower is better.**

This starter is the shipped baseline: peephole cancellation, one-qubit run
resynthesis, and commutative cancellation, all run to a fixpoint. It is the number you
have to beat, and note that **running it longer will not help** — it stops when no rule
applies, so extra time buys nothing unless you add rules.

Where the room is:

  * **Templates.** The baseline only ever cancels or merges a *pair* of gates. Whole
    patterns reduce too, and no pairwise rule can see them. The important one here:
    `H_a H_b CX(b,a) H_a H_b == CX(a,b)` — five gates for one. Hunt for it.
  * **More commutation rules.** The ones implemented are: disjoint qubits; a diagonal
    gate on a CX control; `X` on a CX target; two CXs sharing a control or a target.
    There are more, and each one you add exposes cancellations the baseline misses.
  * **Resynthesis.** Collapse a maximal two-qubit block to its unitary and resynthesise
    it from scratch, rather than rewriting gate by gate.
  * **Search.** Rewriting is non-monotone: sometimes you must make the circuit longer to
    make it much shorter. Simulated annealing or beam search over rewrite sequences
    beats greedy fixpoint iteration, and you have the whole time budget to spend.
  * **Check your work.** Build the unitary and compare before you return. A circuit that
    misses the target scores nothing at all, not a worse score.

Whatever you write must finish inside the per-instance time limit on the competition
page; an answer that arrives late scores the same as no answer at all.
"""

from __future__ import annotations

import math

import numpy as np

#: Fixpoint iteration caps, so a pathological input cannot become an unbounded loop.
BASELINE_MAX_PASSES = 64
STRONGER_MAX_PASSES = 64

H_GATE, S_GATE, SDG_GATE, T_GATE, TDG_GATE, X_GATE, Y_GATE, Z_GATE, CX_GATE = range(9)
GATE_NAMES = ("H", "S", "Sdg", "T", "Tdg", "X", "Y", "Z", "CX")
SINGLE_QUBIT_GATES = (H_GATE, S_GATE, SDG_GATE, T_GATE, TDG_GATE, X_GATE, Y_GATE, Z_GATE)
DIAGONAL_GATES = frozenset({S_GATE, SDG_GATE, T_GATE, TDG_GATE, Z_GATE})

_INVERSE = {
    H_GATE: H_GATE,
    S_GATE: SDG_GATE,
    SDG_GATE: S_GATE,
    T_GATE: TDG_GATE,
    TDG_GATE: T_GATE,
    X_GATE: X_GATE,
    Y_GATE: Y_GATE,
    Z_GATE: Z_GATE,
    CX_GATE: CX_GATE,
}

_SQRT_HALF = 1.0 / math.sqrt(2.0)
_ONE_QUBIT_MATRICES = {
    H_GATE: np.array([[_SQRT_HALF, _SQRT_HALF], [_SQRT_HALF, -_SQRT_HALF]], dtype=np.complex128),
    S_GATE: np.array([[1.0, 0.0], [0.0, 1j]], dtype=np.complex128),
    SDG_GATE: np.array([[1.0, 0.0], [0.0, -1j]], dtype=np.complex128),
    T_GATE: np.array([[1.0, 0.0], [0.0, np.exp(1j * math.pi / 4)]], dtype=np.complex128),
    TDG_GATE: np.array([[1.0, 0.0], [0.0, np.exp(-1j * math.pi / 4)]], dtype=np.complex128),
    X_GATE: np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    Y_GATE: np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128),
    Z_GATE: np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}


def _phase_key(matrix: np.ndarray) -> tuple:
    """Canonical key for a 2x2 unitary modulo global phase."""
    flat = matrix.reshape(-1)
    pivot = int(np.argmax(np.abs(flat)))
    normalised = flat * (abs(flat[pivot]) / flat[pivot])
    return tuple(np.round(normalised, 6).tolist())


def _build_word_table(max_length: int = 3) -> dict:
    """Shortest word of length <= max_length for every one-qubit unitary it reaches.

    Pure, deterministic, and built once at import. This is what lets both optimisers
    collapse a run of consecutive one-qubit gates into its minimal form rather than only
    cancelling literal inverse pairs.
    """
    table: dict = {}
    frontier = [((), np.eye(2, dtype=np.complex128))]
    table[_phase_key(np.eye(2, dtype=np.complex128))] = ()
    for _ in range(max_length):
        nxt = []
        for word, matrix in frontier:
            for gate in SINGLE_QUBIT_GATES:
                grown = _ONE_QUBIT_MATRICES[gate] @ matrix
                key = _phase_key(grown)
                candidate = word + (gate,)
                if key not in table:
                    table[key] = candidate
                    nxt.append((candidate, grown))
        frontier = nxt
    return table


_WORD_TABLE = _build_word_table()


def _resynthesise_run(gates: list[int]) -> list[int] | None:
    """Shortest equivalent word for a run of one-qubit gates, or None if not in the table."""
    matrix = np.eye(2, dtype=np.complex128)
    for gate in gates:
        matrix = _ONE_QUBIT_MATRICES[gate] @ matrix
    word = _WORD_TABLE.get(_phase_key(matrix))
    return list(word) if word is not None else None


# --------------------------------------------------------------------------------------
# Optimisers


def _qubits_of(row) -> tuple[int, ...]:
    gate, qubit_a, qubit_b = int(row[0]), int(row[1]), int(row[2])
    return (qubit_a, qubit_b) if gate == CX_GATE else (qubit_a,)


def _cancels(first: list[int], second: list[int]) -> bool:
    """Whether `second` undoes `first` when the two are adjacent on the same wires."""
    gate_a, gate_b = int(first[0]), int(second[0])
    if gate_b != _INVERSE.get(gate_a, -1):
        return False
    if gate_a == CX_GATE:
        return int(first[1]) == int(second[1]) and int(first[2]) == int(second[2])
    return gate_b != CX_GATE and int(first[1]) == int(second[1])


def peephole_optimise(circuit: list[list[int]]) -> list[list[int]]:
    """Literal-adjacency peephole, run to a fixpoint.

    Two rewrites, both local and both standard:

    * a gate immediately followed by its inverse on the same wires disappears;
    * a maximal run of consecutive one-qubit gates on the *same* qubit is replaced by
      the shortest word with the same action, so `T T` becomes `S`, `S S` becomes `Z`,
      `H Z H` becomes `X`, and so on.

    A real optimiser rather than a straw man, and it converges: running it for more
    passes than it needs changes nothing, which is why headroom over it cannot be
    bought with compute.
    """
    gates = [list(row) for row in circuit]
    for _ in range(BASELINE_MAX_PASSES):
        changed = False

        collapsed: list[list[int]] = []
        for row in gates:
            if collapsed and _cancels(collapsed[-1], row):
                collapsed.pop()
                changed = True
                continue
            collapsed.append(row)
        gates = collapsed

        # Maximal runs of one-qubit gates on one qubit, resynthesised to the shortest
        # word with the same action.
        rebuilt: list[list[int]] = []
        index = 0
        while index < len(gates):
            if int(gates[index][0]) == CX_GATE:
                rebuilt.append(gates[index])
                index += 1
                continue
            qubit = int(gates[index][1])
            end = index
            while (
                end < len(gates)
                and int(gates[end][0]) != CX_GATE
                and int(gates[end][1]) == qubit
            ):
                end += 1
            run = [int(gates[position][0]) for position in range(index, end)]
            shortest = _resynthesise_run(run) if len(run) > 1 else None
            if shortest is not None and len(shortest) < len(run):
                changed = True
                rebuilt.extend([gate, qubit, qubit] for gate in shortest)
            else:
                rebuilt.extend(gates[index:end])
            index = end
        gates = rebuilt

        if not changed:
            break
    return gates


def _commutes(first: list[int], second: list[int]) -> bool:
    """Whether two gates may be exchanged without changing the circuit's unitary.

    Three rules, all exact and all standard:

    * gates on disjoint sets of qubits always commute;
    * a diagonal one-qubit gate on a CX's **control** commutes with that CX;
    * `X` on a CX's **target** commutes with that CX.
    """
    first_qubits, second_qubits = set(_qubits_of(first)), set(_qubits_of(second))
    if not (first_qubits & second_qubits):
        return True
    gate_a, gate_b = int(first[0]), int(second[0])
    for single, two in ((first, second), (second, first)):
        if int(single[0]) != CX_GATE and int(two[0]) == CX_GATE:
            wire, control, target = int(single[1]), int(two[1]), int(two[2])
            if wire == control and int(single[0]) in DIAGONAL_GATES:
                return True
            if wire == target and int(single[0]) == X_GATE:
                return True
    if gate_a == CX_GATE and gate_b == CX_GATE:
        # Two CXs commute when they share a control, or when they share a target.
        if first[1] == second[1] or first[2] == second[2]:
            return True
    return False


def commutation_optimise(circuit: list[list[int]]) -> list[list[int]]:
    """Peephole, plus sliding gates past gates they commute with to expose cancellations.

    This is the step the baseline does not have. The baseline can only cancel what is
    already adjacent; here each gate is slid forward through everything it provably
    commutes with, and when it meets its own inverse — or another one-qubit gate on the
    same wire — the pair is cancelled or merged at the point where they meet. Real
    compilers do exactly this; Qiskit calls it commutative cancellation. It is a
    different algorithm from the baseline, not the baseline given more time: both are
    fixpoint iterations and both stop when nothing more applies.

    Every rewrite moves a gate only across gates `_commutes` certifies, so the circuit's
    unitary is preserved exactly at every step.
    """
    gates = peephole_optimise(circuit)
    for _ in range(STRONGER_MAX_PASSES):
        rewrite = _find_commuting_rewrite(gates)
        if rewrite is None:
            break
        gates = peephole_optimise(rewrite)
    return gates


def _find_commuting_rewrite(gates: list[list[int]]) -> list[list[int]] | None:
    """Apply the first cancellation or merge reachable by commuting moves, if any."""
    for index in range(len(gates)):
        current = gates[index]
        current_qubits = set(_qubits_of(current))
        for probe in range(index + 1, len(gates)):
            other = gates[probe]
            if set(_qubits_of(other)) == current_qubits:
                # `current` has been slid forward to sit just before `other`, which is
                # sound because it commutes with everything in between.
                if _cancels(current, other):
                    return gates[:index] + gates[index + 1 : probe] + gates[probe + 1 :]
                if int(current[0]) != CX_GATE and int(other[0]) != CX_GATE:
                    merged = _resynthesise_run([int(current[0]), int(other[0])])
                    if merged is not None and len(merged) < 2:
                        qubit = int(current[1])
                        replacement = [[gate, qubit, qubit] for gate in merged]
                        return (
                            gates[:index]
                            + gates[index + 1 : probe]
                            + replacement
                            + gates[probe + 1 :]
                        )
                break
            if not _commutes(current, other):
                break
    return None




def solve(instance) -> np.ndarray:
    """Peephole, run resynthesis and commutative cancellation, run to a fixpoint."""
    optimised = commutation_optimise([list(row) for row in instance.circuit.tolist()])
    if not optimised:
        return instance.circuit.copy()
    return np.array(optimised, dtype=np.int64)
