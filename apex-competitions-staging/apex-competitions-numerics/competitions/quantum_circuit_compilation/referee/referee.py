"""quantum_circuit_compilation gym_v1 REFEREE (the scorer sandbox, at /app/referee.py).

Holds everything the submission must not see: the circuit generator, the planted core
length, the reference optimiser and the scoring rule. Drives the player over the per-job
network and writes /data/result.json plus one record per task.

The task: each instance gives you a circuit over a fixed gate set. Return any circuit over
the same gate set whose unitary matches it, up to global phase. The score is the gate
count, lower being better, so the reported ratio is the reference's gate count over the
submission's.

Gate set, indexed by the first column of a circuit row:

    0  H       Hadamard
    1  S       phase, sqrt(Z)
    2  Sdg     S inverse
    3  T       pi/8 phase
    4  Tdg     T inverse
    5  X       Pauli X
    6  Y       Pauli Y
    7  Z       Pauli Z
    8  CX      controlled-NOT: column 1 is the control, column 2 the target

Equality is checked up to global phase, which is the standard convention: a global phase
is unobservable, so two circuits differing only by one are the same program. Everything
else must match to 1e-8 on every entry of the 2^q x 2^q unitary, against an accumulated
numerical error of order 1e-14, because a circuit that is nearly right computes the wrong
thing.

Instances are *planted*: a short core circuit is expanded by individually reversible
rewrites, and the inserted inverse pairs are slid apart past gates on other wires. A
uniformly random Clifford+T word is the degenerate case here -- it has almost no
redundancy, every optimiser removes the same handful of gates, and there is no headroom.

Provenance: inspired by Google Quantum AI's Verifiable Quantum Circuit Compilation
challenge (listed on openchallengelist.com, run on Kaggle). This is the standard
formulation of circuit compilation -- fixed gate set, match the target unitary, minimise
gate count -- and is NOT a faithful reproduction of their scoring, their gate set or their
instance generator, none of which are reproduced here.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from gym_v1.client import PlayerClient, PlayerError
from gym_v1.referee import GameResult, Referee, RefereeContext

HISTORY_DIR = Path("/data/history")
RECORD_FORMAT = "quantum_circuit_compilation/1"

#: Per-task wall clock the player gets to answer. A boundary, not a quantity: it decides
#: whether a response counted at all, never how much it was worth. Nothing in raw_score is
#: measured in wall-clock time, so a throttled host changes nothing about the result.
DEADLINE_MS = 4000

#: Ratio ceiling, so no single task can carry the mean.
MAX_RATIO = 5.0

#: Tolerance on the unitary match. Tight on purpose: accumulated floating-point error over
#: a few hundred 32x32 unitary products is of order 1e-14, so 1e-8 leaves six orders of
#: magnitude of slack and still cannot admit a circuit that is actually wrong.
UNITARY_TOLERANCE = 1e-8

#: A submission may not be longer than this multiple of the circuit it was given. Bounds
#: the work the referee does on a hostile submission.
MAX_GATES_FACTOR = 4

#: Reference-optimiser budget, named so it cannot run away. Both optimisers below are
#: fixpoint iterations and converge far inside this.
MAX_PASSES = 64

H_GATE, S_GATE, SDG_GATE, T_GATE, TDG_GATE, X_GATE, Y_GATE, Z_GATE, CX_GATE = range(9)
GATE_NAMES = ("H", "S", "Sdg", "T", "Tdg", "X", "Y", "Z", "CX")
SINGLE_QUBIT_GATES = (H_GATE, S_GATE, SDG_GATE, T_GATE, TDG_GATE, X_GATE, Y_GATE, Z_GATE)

#: Gates diagonal in the computational basis. These commute with a CX's control wire;
#: X commutes with a CX's target wire.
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


def _task_rng(seed: int, index: int, label: str) -> np.random.Generator:
    """Deterministic per-task, per-structure randomness.

    Everything derives from the platform's injected SEED and the task index, so the same
    round regenerates identically in the referee no matter where it runs. Separate labels
    keep the planted core stable when the obfuscation changes, and nothing a miner can
    observe narrows a future round's draw.
    """
    payload = f"apex-qcc-v1|{seed}|{index}|{label}".encode()
    digest = hashlib.blake2b(payload, digest_size=32).digest()
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))


# ------------------------------------------------------------------------- unitaries


def _embed_single(matrix: np.ndarray, qubit: int, num_qubits: int) -> np.ndarray:
    """Place a 2x2 gate on `qubit` of a `num_qubits` register, qubit 0 most significant."""
    result = np.array([[1.0 + 0j]], dtype=np.complex128)
    for index in range(num_qubits):
        result = np.kron(result, matrix if index == qubit else np.eye(2, dtype=np.complex128))
    return result


def _embed_cx(control: int, target: int, num_qubits: int) -> np.ndarray:
    dimension = 1 << num_qubits
    matrix = np.zeros((dimension, dimension), dtype=np.complex128)
    control_bit = num_qubits - 1 - control
    target_bit = num_qubits - 1 - target
    for basis in range(dimension):
        image = basis ^ (1 << target_bit) if (basis >> control_bit) & 1 else basis
        matrix[image, basis] = 1.0
    return matrix


_GATE_CACHE: dict[tuple[int, int, int, int], np.ndarray] = {}


def gate_unitary(gate: int, qubit_a: int, qubit_b: int, num_qubits: int) -> np.ndarray:
    """Embedded unitary of one gate. Cached: the referee builds these a few hundred
    thousand times a round and they depend only on their arguments."""
    key = (gate, qubit_a, qubit_b, num_qubits)
    cached = _GATE_CACHE.get(key)
    if cached is None:
        cached = (
            _embed_cx(qubit_a, qubit_b, num_qubits)
            if gate == CX_GATE
            else _embed_single(_ONE_QUBIT_MATRICES[gate], qubit_a, num_qubits)
        )
        _GATE_CACHE[key] = cached
    return cached


def circuit_unitary(circuit, num_qubits: int) -> np.ndarray:
    """Unitary of a gate list, applied left to right."""
    accumulated = np.eye(1 << num_qubits, dtype=np.complex128)
    for gate, qubit_a, qubit_b in circuit:
        accumulated = gate_unitary(int(gate), int(qubit_a), int(qubit_b), num_qubits) @ accumulated
    return accumulated


def matches_up_to_phase(candidate: np.ndarray, target: np.ndarray) -> bool:
    product = target.conj().T @ candidate
    phase = product[0, 0]
    if abs(abs(phase) - 1.0) > UNITARY_TOLERANCE:
        # The (0,0) entry of a phase multiple of the identity has modulus 1. Anything else
        # means the circuits differ by more than a global phase.
        return False
    identity = np.eye(product.shape[0], dtype=np.complex128)
    return bool(np.allclose(product, phase * identity, atol=UNITARY_TOLERANCE, rtol=0.0))


# ------------------------------------------- one-qubit word table and the optimisers


def _phase_key(matrix: np.ndarray) -> tuple:
    """Canonical key for a 2x2 unitary modulo global phase."""
    flat = matrix.reshape(-1)
    pivot = int(np.argmax(np.abs(flat)))
    normalised = flat * (abs(flat[pivot]) / flat[pivot])
    return tuple(np.round(normalised, 6).tolist())


def _build_word_table(max_length: int = 3) -> dict:
    """Shortest word of length <= max_length for every one-qubit unitary it reaches.

    Pure, deterministic, and built once at import. This is what lets the optimiser
    collapse a run of consecutive one-qubit gates into its minimal form rather than only
    cancelling literal inverse pairs.
    """
    table: dict = {_phase_key(np.eye(2, dtype=np.complex128)): ()}
    frontier = [((), np.eye(2, dtype=np.complex128))]
    for _ in range(max_length):
        nxt = []
        for word, matrix in frontier:
            for gate in SINGLE_QUBIT_GATES:
                grown = _ONE_QUBIT_MATRICES[gate] @ matrix
                key = _phase_key(grown)
                if key not in table:
                    table[key] = word + (gate,)
                    nxt.append((word + (gate,), grown))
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

    Two rewrites, both local and both standard: a gate immediately followed by its inverse
    on the same wires disappears, and a maximal run of consecutive one-qubit gates on the
    same qubit is replaced by the shortest word with the same action, so `T T` becomes `S`
    and `H Z H` becomes `X`.
    """
    gates = [list(row) for row in circuit]
    for _ in range(MAX_PASSES):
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
            if int(gates[index][0]) == CX_GATE:
                rebuilt.append(gates[index])
                index += 1
                continue
            qubit = int(gates[index][1])
            end = index
            while end < len(gates) and int(gates[end][0]) != CX_GATE and int(gates[end][1]) == qubit:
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

    Three rules, all exact and all standard: gates on disjoint sets of qubits always
    commute; a diagonal one-qubit gate on a CX's control commutes with that CX; `X` on a
    CX's target commutes with that CX.
    """
    first_qubits, second_qubits = set(_qubits_of(first)), set(_qubits_of(second))
    if not (first_qubits & second_qubits):
        return True
    for single, two in ((first, second), (second, first)):
        if int(single[0]) != CX_GATE and int(two[0]) == CX_GATE:
            wire, control, target = int(single[1]), int(two[1]), int(two[2])
            if wire == control and int(single[0]) in DIAGONAL_GATES:
                return True
            if wire == target and int(single[0]) == X_GATE:
                return True
    if int(first[0]) == CX_GATE and int(second[0]) == CX_GATE:
        # Two CXs commute when they share a control, or when they share a target.
        if first[1] == second[1] or first[2] == second[2]:
            return True
    return False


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


def commutation_optimise(circuit: list[list[int]]) -> list[list[int]]:
    """Peephole, plus sliding gates past gates they commute with to expose cancellations.

    Each gate is slid forward through everything it provably commutes with, and when it
    meets its own inverse -- or another one-qubit gate on the same wire -- the pair is
    cancelled or merged at the point where they meet. Real compilers do exactly this;
    Qiskit calls it commutative cancellation. Every rewrite moves a gate only across gates
    `_commutes` certifies, so the circuit's unitary is preserved exactly at every step.
    """
    gates = peephole_optimise(circuit)
    for _ in range(MAX_PASSES):
        rewrite = _find_commuting_rewrite(gates)
        if rewrite is None:
            break
        gates = peephole_optimise(rewrite)
    return gates


# ------------------------------------------------------------------------- instances


def _random_gate(rng, num_qubits: int) -> list[int]:
    if num_qubits > 1 and int(rng.integers(0, 10)) < 3:
        control = int(rng.integers(0, num_qubits))
        target = int(rng.integers(0, num_qubits - 1))
        if target >= control:
            target += 1
        return [CX_GATE, control, target]
    gate = SINGLE_QUBIT_GATES[int(rng.integers(0, len(SINGLE_QUBIT_GATES)))]
    qubit = int(rng.integers(0, num_qubits))
    return [gate, qubit, qubit]


def _expand_one_gate(gates: list[list[int]], rng) -> None:
    """Replace one gate by a longer equivalent word. Individually reversible."""
    rewrites = {
        Z_GATE: ([S_GATE, S_GATE], [H_GATE, X_GATE, H_GATE]),
        S_GATE: ([T_GATE, T_GATE],),
        SDG_GATE: ([TDG_GATE, TDG_GATE],),
        X_GATE: ([H_GATE, Z_GATE, H_GATE],),
        # Y = i * X Z, and global phase is unobservable, so this is an equality here.
        Y_GATE: ([X_GATE, Z_GATE],),
    }
    positions = [i for i, row in enumerate(gates) if int(row[0]) in rewrites]
    if not positions:
        return
    position = int(positions[int(rng.integers(0, len(positions)))])
    qubit = int(gates[position][1])
    options = rewrites[int(gates[position][0])]
    chosen = options[int(rng.integers(0, len(options)))]
    gates[position : position + 1] = [[gate, qubit, qubit] for gate in chosen]


def _flip_a_cx(gates: list[list[int]], rng) -> None:
    """Replace one CX by its Hadamard-conjugated reverse: a 1-for-5 expansion.

    `CX(a, b) == (H_a H_b) CX(b, a) (H_a H_b)` exactly.
    """
    positions = [i for i, row in enumerate(gates) if int(row[0]) == CX_GATE]
    if not positions:
        return
    position = int(positions[int(rng.integers(0, len(positions)))])
    control, target = int(gates[position][1]), int(gates[position][2])
    gates[position : position + 1] = [
        [H_GATE, control, control],
        [H_GATE, target, target],
        [CX_GATE, target, control],
        [H_GATE, control, control],
        [H_GATE, target, target],
    ]


def _insert_cancelling_pair(gates: list[list[int]], rng, num_qubits: int, slide: int) -> None:
    """Insert `g g^-1`, then slide the second half past gates on other wires.

    The pair is an identity wherever it sits, so the circuit's unitary is unchanged.
    Sliding it apart is what makes the redundancy invisible to a purely local optimiser.
    """
    gate = _random_gate(rng, num_qubits)
    inverse = [_INVERSE[int(gate[0])], gate[1], gate[2]]
    position = int(rng.integers(0, len(gates) + 1))
    gates[position:position] = [gate, inverse]

    moved = position + 1
    for _ in range(int(rng.integers(0, slide + 1))):
        if moved + 1 >= len(gates):
            break
        if not _commutes(gates[moved], gates[moved + 1]):
            break
        gates[moved], gates[moved + 1] = gates[moved + 1], gates[moved]
        moved += 1


def build_instance(seed: int, index: int, conditions: dict[str, Any]) -> dict[str, Any]:
    """Build a short circuit, then obfuscate it into a longer equivalent one."""
    num_qubits = int(conditions["qubits"])
    core_length = int(conditions["core_length"])
    target_length = int(conditions["target_length"])
    slide = int(conditions["slide"])

    core_rng = _task_rng(seed, index, "core")
    grow_rng = _task_rng(seed, index, "obfuscate")

    gates = [_random_gate(core_rng, num_qubits) for _ in range(core_length)]
    while len(gates) < target_length:
        roll = int(grow_rng.integers(0, 6))
        if roll == 0 and len(gates) + 3 <= target_length:
            _expand_one_gate(gates, grow_rng)
        elif roll <= 2 and num_qubits > 1 and len(gates) + 5 <= target_length:
            _flip_a_cx(gates, grow_rng)
        else:
            _insert_cancelling_pair(gates, grow_rng, num_qubits, slide)

    circuit = [list(row) for row in gates[:target_length]]
    # The truncation above can only happen at a rewrite boundary because every expansion
    # checks the budget first, but the target is recomputed from the final list
    # regardless: the target is whatever the shipped circuit computes.
    return {
        "num_qubits": num_qubits,
        "circuit": circuit,
        "target": circuit_unitary(circuit, num_qubits),
        "planted_length": core_length,
        "length": len(circuit),
    }


# --------------------------------------------------------------------------- scoring


def normalise_circuit(instance: dict[str, Any], action: Any) -> np.ndarray | str:
    """Turn a player response into an (L, 3) int64 gate list, or a rejection reason.

    Every response is attacker-controlled input. Anything malformed resolves to a reason
    the caller turns into a deliberate zero -- never an exception, never a default that
    carries credit.
    """
    num_qubits = instance["num_qubits"]
    if action is None:
        return "no action returned"
    if isinstance(action, (str, bytes, int, float, bool)):
        return f"action must be a 2-D array of gates, got {type(action).__name__}"
    try:
        array = np.asarray(action)
    except Exception:  # noqa: BLE001
        return "action could not be read as an array"

    # dtype.kind, not issubdtype(..., np.number): timedelta64 subclasses signedinteger,
    # passes that test, then raises on the integrality check below.
    if array.dtype.kind not in "biuf":
        return f"action must be numeric, got dtype {array.dtype}"
    if array.ndim != 2 or array.shape[1] != 3:
        return f"action must have shape (L, 3), got {array.shape}"
    length = int(array.shape[0])
    if length < 1:
        return "action must contain at least one gate"
    cap = MAX_GATES_FACTOR * instance["length"]
    if length > cap:
        return f"circuit of {length} gates exceeds the cap of {cap}"
    if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
        return "action contains NaN or infinity"
    if not np.all(array == np.floor(array)):
        return "gate rows must contain whole numbers"
    # Range-checked before the cast: a uint64 near its maximum wraps silently into a valid
    # index, and a float beyond int64 range is undefined behaviour on cast.
    if array.min() < 0 or array.max() >= max(len(GATE_NAMES), num_qubits):
        return "gate rows contain an out-of-range entry"
    gates = array.astype(np.int64)

    if gates[:, 0].max() >= len(GATE_NAMES):
        return f"gate ids must lie in [0, {len(GATE_NAMES)})"
    if gates[:, 1].max() >= num_qubits:
        return f"qubit indices must lie in [0, {num_qubits})"
    two_qubit = gates[:, 0] == CX_GATE
    if np.any(two_qubit):
        targets = gates[two_qubit, 2]
        if targets.max() >= num_qubits:
            return f"CX target must lie in [0, {num_qubits})"
        if np.any(targets == gates[two_qubit, 1]):
            return "CX control and target must differ"
    return gates


def reference_circuit(instance: dict[str, Any]) -> list[list[int]]:
    """Peephole plus commutative cancellation, run to a fixpoint.

    This is the yardstick every task is scored against, not a bar to clear, and it is
    deliberately the strong version rather than a literal-adjacency pass. A naive peephole
    would be beaten on day one by anyone who implemented the commutation rule every real
    compiler already has, the board would top out immediately, and the competition would
    teach us nothing. So the rule is in the reference.

    It converges: running it for more passes than it needs changes nothing, which is why
    headroom over it cannot be bought with compute.
    """
    optimised = commutation_optimise([list(row) for row in instance["circuit"]])
    # Degenerate only if the whole circuit cancelled, which the planted core prevents;
    # kept so the reference can never be an empty circuit the scorer must special-case.
    return optimised if optimised else [list(row) for row in instance["circuit"]]


def observation_for(instance: dict[str, Any]) -> dict[str, Any]:
    """What the player is given: the circuit and its width. Nothing else.

    The target unitary is exactly what the given circuit computes, so the player can form
    it itself; it is not transmitted, and neither is the planted core length, which would
    tell a submission how far there is left to go.
    """
    return {
        "num_qubits": instance["num_qubits"],
        "circuit": [list(row) for row in instance["circuit"]],
    }


def write_record(index: int, record: dict[str, Any]) -> None:
    """Persist one task's record. Best-effort: a failed write never changes a score."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"task-{index:04d}.json").write_text(json.dumps(record, indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"record write failed for task {index}: {exc}", file=sys.stderr)


CONDITION_KEYS = ("qubits", "core_length", "target_length", "slide")


class QuantumCircuitCompilationReferee(Referee):
    def play_game(self, ctx: RefereeContext, players: list[PlayerClient]) -> GameResult:
        started = time.monotonic()
        config = ctx.config or {}
        tasks = config.get("tasks", [])
        player = players[0]

        ratios: list[float] = []
        summary: list[dict[str, Any]] = []
        solved = 0

        for index, task in enumerate(tasks):
            conditions = {key: task[key] for key in CONDITION_KEYS}
            instance = build_instance(ctx.seed, index, conditions)
            reference_length = len(reference_circuit(instance))

            try:
                action = player.act(observation=observation_for(instance), deadline_ms=DEADLINE_MS)
                fault = ""
            except PlayerError as exc:
                action, fault = None, f"player fault: {exc}"
            except Exception as exc:  # noqa: BLE001
                # Anything the transport can raise resolves to a scored zero for this
                # task. An exception escaping here would be a referee failure charged to
                # the competition rather than to the submission, which would make crashing
                # the scorer pay better than answering badly.
                action, fault = None, f"player fault: {type(exc).__name__}"

            outcome = normalise_circuit(instance, action) if not fault else fault
            length, ratio = 0, 0.0
            if isinstance(outcome, str):
                reason = fault or outcome
            else:
                try:
                    produced = circuit_unitary(outcome, instance["num_qubits"])
                    equivalent = matches_up_to_phase(produced, instance["target"])
                except Exception as exc:  # noqa: BLE001
                    produced, equivalent = None, False
                    reason = f"circuit could not be simulated: {type(exc).__name__}"
                else:
                    reason = "scored" if equivalent else "circuit does not implement the target unitary"
                if equivalent:
                    length = int(outcome.shape[0])
                    # Fewer gates is better, so the ratio inverts. Bounded above so one
                    # task cannot carry the mean, and every task is required: a rejected
                    # task contributes 0.0 rather than dropping out of the denominator.
                    ratio = min(MAX_RATIO, reference_length / length) if length > 0 else 0.0
                    solved += 1

            ratios.append(ratio)
            row = {
                "format": RECORD_FORMAT,
                "task": task.get("task_name", f"task-{index}"),
                "conditions": conditions,
                "terminal_reason": reason,
                "given_length": instance["length"],
                "reference_length": reference_length,
                "submitted_length": length,
                "planted_length": instance["planted_length"],
                "ratio": ratio,
            }
            summary.append(row)
            write_record(index, row)

        raw = sum(ratios) / len(ratios) if ratios else 0.0
        return GameResult(
            raw_scores=[raw],
            winner=0 if solved else -1,
            terminal_reason="scored",
            steps=len(tasks),
            metadata={
                "format": RECORD_FORMAT,
                "tasks": len(tasks),
                "scored": solved,
                "mean_ratio_to_reference": raw,
                "per_task": summary,
                "eval_time_in_seconds": time.monotonic() - started,
            },
        )


if __name__ == "__main__":
    QuantumCircuitCompilationReferee().run()
