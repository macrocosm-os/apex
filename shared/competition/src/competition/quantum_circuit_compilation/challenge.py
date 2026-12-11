"""Quantum circuit compilation — find a shorter circuit for the same unitary.

A quantum program is a sequence of gates drawn from the hardware's native gate set.
Two different sequences can implement the same unitary, and shorter sequences run
faster and accumulate less noise, so every quantum toolchain contains an optimiser that
rewrites a circuit into an equivalent shorter one. Doing that well is an open problem:
the rewrite rules interact, the search space is enormous, and the best known optimisers
still leave gates on the table.

Each instance gives you a **target unitary** and a **circuit that implements it**. Your
job is to return any circuit over the same gate set whose unitary matches the target.
Score is the number of gates. **Lower is better.**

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

Equality is checked **up to global phase**, which is the standard convention: a global
phase is unobservable, so two circuits differing only by one are the same program.
Everything else must match to a tight tolerance (1e-8 on every entry of the 2^q x 2^q
unitary, against an accumulated numerical error of order 1e-14), because a circuit that
is nearly right computes the wrong thing.

Provenance: inspired by Google Quantum AI's Verifiable Quantum Circuit Compilation
challenge (listed on openchallengelist.com, run on Kaggle). This is the **standard
formulation** of circuit compilation — fixed gate set, match the target unitary,
minimise gate count — and is **not a faithful reproduction of their scoring**, their
gate set, or their instance generator, none of which are reproduced here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..openkit import Challenge, Track, Verdict
from ..openkit.rng import derive, generator

#: Tolerance on the unitary match. Tight on purpose: accumulated floating-point error
#: over a few hundred 32x32 unitary products is of order 1e-14, so 1e-8 leaves six
#: orders of magnitude of slack and still cannot admit a circuit that is actually wrong.
UNITARY_TOLERANCE = 1e-8

#: A submission may not be longer than this multiple of the circuit it was given.
#: Bounds the work the verifier does on a hostile submission.
MAX_GATES_FACTOR = 4

#: Reference-solver budget, named so it cannot run away. Both optimisers below are
#: fixpoint iterations and converge far inside these.
BASELINE_MAX_PASSES = 64
STRONGER_MAX_PASSES = 64

H_GATE, S_GATE, SDG_GATE, T_GATE, TDG_GATE, X_GATE, Y_GATE, Z_GATE, CX_GATE = range(9)
GATE_NAMES = ("H", "S", "Sdg", "T", "Tdg", "X", "Y", "Z", "CX")
SINGLE_QUBIT_GATES = (H_GATE, S_GATE, SDG_GATE, T_GATE, TDG_GATE, X_GATE, Y_GATE, Z_GATE)

#: Gates that are diagonal in the computational basis. These commute with a CX's
#: control wire; X commutes with a CX's target wire.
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


@dataclass(frozen=True)
class CircuitInstance:
    """A target unitary, and a circuit that implements it."""

    num_qubits: int
    circuit: np.ndarray  # (L, 3) int64 rows of (gate, qubit_a, qubit_b)
    target: np.ndarray  # (2**q, 2**q) complex128
    planted_length: int  # length of the circuit before obfuscation; an upper bound on the optimum

    @property
    def length(self) -> int:
        return int(self.circuit.shape[0])


# --------------------------------------------------------------------------------------
# Unitaries
# --------------------------------------------------------------------------------------


def _embed_single(matrix: np.ndarray, qubit: int, num_qubits: int) -> np.ndarray:
    """Place a 2x2 gate on `qubit` of a `num_qubits` register, qubit 0 most significant."""
    result = np.array([[1.0 + 0j]], dtype=np.complex128)
    for index in range(num_qubits):
        factor = matrix if index == qubit else np.eye(2, dtype=np.complex128)
        result = np.kron(result, factor)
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


def gate_unitary(gate: int, qubit_a: int, qubit_b: int, num_qubits: int) -> np.ndarray:
    if gate == CX_GATE:
        return _embed_cx(qubit_a, qubit_b, num_qubits)
    return _embed_single(_ONE_QUBIT_MATRICES[gate], qubit_a, num_qubits)


def circuit_unitary(circuit, num_qubits: int) -> np.ndarray:
    """Unitary of a gate list, applied left to right."""
    dimension = 1 << num_qubits
    accumulated = np.eye(dimension, dtype=np.complex128)
    for gate, qubit_a, qubit_b in circuit:
        accumulated = gate_unitary(int(gate), int(qubit_a), int(qubit_b), num_qubits) @ accumulated
    return accumulated


def _matches_up_to_phase(candidate: np.ndarray, target: np.ndarray) -> bool:
    product = target.conj().T @ candidate
    dimension = product.shape[0]
    phase = product[0, 0]
    if abs(abs(phase) - 1.0) > UNITARY_TOLERANCE:
        # The (0,0) entry of a phase multiple of the identity has modulus 1. Anything
        # else means the circuits differ by more than a global phase.
        return False
    return bool(np.allclose(product, phase * np.eye(dimension), atol=UNITARY_TOLERANCE, rtol=0.0))


# --------------------------------------------------------------------------------------
# One-qubit word table: the shortest word over the gate set for each reachable unitary.
# --------------------------------------------------------------------------------------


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
# --------------------------------------------------------------------------------------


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


class QuantumCircuitCompilation(Challenge):
    name = "quantum_circuit_compilation"
    summary = "Shorten a quantum circuit while preserving its unitary"
    provenance = (
        "Inspired by Google Quantum AI's Verifiable Quantum Circuit Compilation "
        "challenge (openchallengelist.com / Kaggle). Standard formulation of circuit "
        "compilation — fixed gate set, exact unitary match up to global phase, minimise "
        "gate count — NOT a faithful reproduction of their scoring, gate set or "
        "instance generator, none of which are reproduced here."
    )
    higher_is_better = False

    @property
    def tracks(self) -> list[Track]:
        return [
            Track(
                name="q3-depth60",
                params={"qubits": 3, "core_length": 24, "target_length": 60, "slide": 2},
                description=(
                    "3 qubits, 60 gates, lightly obfuscated. On three wires almost "
                    "everything shares a qubit with almost everything, so commuting "
                    "rewrites have little room and most of the redundancy is local."
                ),
            ),
            Track(
                name="q4-depth110",
                params={"qubits": 4, "core_length": 40, "target_length": 110, "slide": 4},
                description=(
                    "4 qubits, 110 gates, with redundancy deliberately separated by "
                    "gates on other wires. The middle tier, and the first where "
                    "commutation matters more than locality."
                ),
            ),
            Track(
                name="q5-depth180",
                params={"qubits": 5, "core_length": 56, "target_length": 180, "slide": 7},
                description=(
                    "5 qubits, 180 gates, heavily obfuscated and widely separated. With "
                    "five wires most gate pairs act on disjoint qubits, so cancellable "
                    "pairs can sit far apart and a purely local optimiser cannot see "
                    "them. The research tier."
                ),
            ),
        ]

    def generate_instance(self, seed: bytes, track: Track) -> CircuitInstance:
        """Build a short circuit, then obfuscate it into a longer equivalent one.

        Uniformly random circuits were tried first and are the degenerate case here:
        a random Clifford+T word has almost no redundancy, every optimiser removes
        the same handful of gates, and the competition has no headroom. So instances
        are *planted*: a short core circuit is expanded by identity insertions and
        local rewrites, each of which is individually reversible, and the inserted
        inverse pairs are then slid apart past gates on other wires. The circuit the
        miner sees is therefore known to be compressible to at most `core_length`
        gates, and the question is how much of that an optimiser can actually recover.
        """
        num_qubits = int(track.params["qubits"])
        core_length = int(track.params["core_length"])
        target_length = int(track.params["target_length"])
        slide = int(track.params["slide"])

        core_rng = generator(derive(seed, "core"))
        grow_rng = generator(derive(seed, "obfuscate"))

        gates = [self._random_gate(core_rng, num_qubits) for _ in range(core_length)]

        while len(gates) < target_length:
            roll = int(grow_rng.integers(0, 6))
            if roll == 0 and len(gates) + 3 <= target_length:
                self._expand_one_gate(gates, grow_rng)
            elif roll <= 2 and num_qubits > 1 and len(gates) + 5 <= target_length:
                self._flip_a_cx(gates, grow_rng)
            else:
                self._insert_cancelling_pair(gates, grow_rng, num_qubits, slide)

        circuit = np.array(gates[:target_length], dtype=np.int64)
        # The truncation above can only happen at a rewrite boundary because every
        # expansion checks the budget first, but recompute the unitary from the final
        # list regardless: the target is whatever the shipped circuit computes.
        target = circuit_unitary(circuit, num_qubits)
        return CircuitInstance(
            num_qubits=num_qubits,
            circuit=circuit,
            target=target,
            planted_length=core_length,
        )

    @staticmethod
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

    @staticmethod
    def _expand_one_gate(gates: list[list[int]], rng) -> None:
        """Replace one gate by a longer equivalent word. Individually reversible."""
        rewrites = {
            Z_GATE: ([S_GATE, S_GATE], [H_GATE, X_GATE, H_GATE]),
            S_GATE: ([T_GATE, T_GATE],),
            SDG_GATE: ([TDG_GATE, TDG_GATE],),
            X_GATE: ([H_GATE, Z_GATE, H_GATE],),
            # Y = i * X Z, and global phase is unobservable, so this is an equality
            # for the purposes of this competition.
            Y_GATE: ([X_GATE, Z_GATE],),
        }
        positions = [i for i, row in enumerate(gates) if int(row[0]) in rewrites]
        if not positions:
            return
        position = int(positions[int(rng.integers(0, len(positions)))])
        qubit = int(gates[position][1])
        options = rewrites[int(gates[position][0])]
        chosen = options[int(rng.integers(0, len(options)))]
        gates[position : position + 1] = [[g, qubit, qubit] for g in chosen]

    @staticmethod
    def _flip_a_cx(gates: list[list[int]], rng) -> None:
        """Replace one CX by its Hadamard-conjugated reverse: a 1-for-5 expansion.

        `CX(a, b) == (H_a H_b) CX(b, a) (H_a H_b)` exactly. Undoing it needs a template
        rewrite — recognising all five gates as one pattern — which neither local
        cancellation nor commutation can do, so this is the redundancy that separates
        the shipped baseline from the reference solver.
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

    @staticmethod
    def _insert_cancelling_pair(gates: list[list[int]], rng, num_qubits: int, slide: int) -> None:
        """Insert `g g^-1`, then slide the second half past gates on other wires.

        The pair is an identity wherever it sits, so the circuit's unitary is unchanged.
        Sliding it apart is what makes the redundancy invisible to a purely local
        optimiser: the two halves end up separated by gates that commute with them.
        """
        gate = QuantumCircuitCompilation._random_gate(rng, num_qubits)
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

    def verify(self, instance: CircuitInstance, solution) -> Verdict:
        try:
            circuit = self._as_circuit(instance, solution)
        except ValueError as exc:
            return Verdict.reject(str(exc))
        try:
            produced = circuit_unitary(circuit, instance.num_qubits)
        except Exception as exc:  # noqa: BLE001 - never let a hostile input escape as a fault
            return Verdict.reject(f"circuit could not be simulated: {exc}")
        if not _matches_up_to_phase(produced, instance.target):
            return Verdict.reject("circuit does not implement the target unitary (up to global phase)")
        return Verdict.ok()

    def score(self, instance: CircuitInstance, solution) -> float:
        """Gate count. Lower is better."""
        return float(self._as_circuit(instance, solution).shape[0])

    def baseline(self, instance: CircuitInstance) -> np.ndarray:
        """Peephole plus commutative cancellation, run to a fixpoint.

        Deliberately the strong version rather than a literal-adjacency pass. A naive
        peephole would be beaten on day one by anyone who implemented the commutation
        rule every real compiler already has, the board would top out immediately, and
        the competition would teach us nothing. So the rule is shipped.
        """
        optimised = commutation_optimise([list(row) for row in instance.circuit.tolist()])
        if not optimised:
            # Degenerate only if the whole circuit cancelled, which the generator's
            # planted core prevents; kept so the baseline can never return an empty
            # array that the verifier would have to special-case.
            return instance.circuit.copy()
        return np.array(optimised, dtype=np.int64)

    def describe_instance(self, instance: CircuitInstance) -> dict:
        return {
            "qubits": instance.num_qubits,
            "gates": instance.length,
            "planted_length": instance.planted_length,
        }

    @staticmethod
    def _as_circuit(instance: CircuitInstance, solution) -> np.ndarray:
        """Normalise a submission into an `(L, 3)` int64 gate list."""
        if solution is None:
            raise ValueError("solution is None")
        if isinstance(solution, (str, bytes, int, float, bool)):
            raise ValueError(f"solution must be a 2-D array of gates, got {type(solution).__name__}")

        try:
            array = np.asarray(solution)
        except Exception as exc:  # noqa: BLE001 - attacker-controlled input
            raise ValueError(f"solution could not be read as an array: {exc}") from None

        # dtype.kind, not np.issubdtype(..., np.number): timedelta64 passes that test
        # and then raises on the integrality check below.
        if array.dtype.kind not in "biuf":
            raise ValueError(f"solution must be numeric, got dtype {array.dtype}")
        if array.ndim != 2 or array.shape[1] != 3:
            raise ValueError(f"solution must have shape (L, 3), got {array.shape}")
        length = int(array.shape[0])
        if length < 1:
            raise ValueError("solution must contain at least one gate")
        cap = MAX_GATES_FACTOR * instance.length
        if length > cap:
            raise ValueError(f"circuit of {length} gates exceeds the cap of {cap}")
        if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
            raise ValueError("solution contains NaN or infinity")
        if not np.all(array == np.floor(array)):
            raise ValueError("gate rows must contain integers")
        # Range-checked before the cast: a uint64 near its maximum wraps silently.
        if array.min() < 0 or array.max() >= max(len(GATE_NAMES), instance.num_qubits):
            raise ValueError("gate rows contain an out-of-range entry")
        gates = array.astype(np.int64)

        if gates[:, 0].max() >= len(GATE_NAMES):
            raise ValueError(f"gate ids must lie in [0, {len(GATE_NAMES)})")
        if gates[:, 1].max() >= instance.num_qubits:
            raise ValueError(f"qubit indices must lie in [0, {instance.num_qubits})")
        two_qubit = gates[:, 0] == CX_GATE
        if np.any(two_qubit):
            targets = gates[two_qubit, 2]
            if targets.max() >= instance.num_qubits:
                raise ValueError(f"CX target must lie in [0, {instance.num_qubits})")
            if np.any(targets == gates[two_qubit, 1]):
                raise ValueError("CX control and target must differ")
        return gates


def _reachable_gate_on_wire(
    gates: list[list[int]], origin: int, wire: int, direction: int
) -> int | None:
    """Index of the nearest gate touching `wire` that can be moved adjacent to `origin`.

    Walks outward from `origin` in `direction` (+1 forward, -1 backward), skipping
    gates that a one-qubit gate on `wire` could be moved across, and stops at the first
    gate that touches `wire` or that blocks the move. Returns that gate's index when it
    touches `wire`, otherwise None.
    """
    probe = [H_GATE, wire, wire]
    position = origin + direction
    while 0 <= position < len(gates):
        row = gates[position]
        if wire in _qubits_of(row):
            return position
        # The gate being moved is the one on `wire`, so it is that gate's commutation
        # that decides, not the CX's.
        if not _commutes(probe, row):
            return None
        position += direction
    return None


def _undo_hadamard_sandwich(gates: list[list[int]]) -> list[list[int]] | None:
    """Rewrite `H_a H_b CX(b,a) H_a H_b` back into `CX(a,b)`, a 5-for-1 saving.

    The identity is exact: conjugating a CX by Hadamards on both wires reverses its
    direction. Recognising it is a *template* rewrite — it matches a pattern of five
    gates at once and no individual pair of them cancels — which is why neither the
    baseline's peephole nor its commutation rule can find it.

    Gates are located through `_reachable_gate_on_wire`, so the four Hadamards may be
    separated from the CX by anything that commutes with it.
    """
    for index, row in enumerate(gates):
        if int(row[0]) != CX_GATE:
            continue
        control, target = int(row[1]), int(row[2])
        found = []
        for wire in (control, target):
            for direction in (-1, 1):
                position = _reachable_gate_on_wire(gates, index, wire, direction)
                if position is None or int(gates[position][0]) != H_GATE:
                    found = None
                    break
                found.append(position)
            if found is None:
                break
        if not found or len(set(found)) != 4:
            continue
        rewritten = [
            r for position, r in enumerate(gates) if position not in set(found) and position != index
        ]
        insert_at = sum(1 for position in range(index) if position not in set(found))
        rewritten.insert(insert_at, [CX_GATE, target, control])
        return rewritten
    return None


def stronger_solver(instance: CircuitInstance) -> np.ndarray:
    """Template rewriting on top of the baseline's peephole-and-commutation pass.

    Not shipped to miners. It is the audit's evidence that the baseline leaves room,
    and that the room is algorithmic rather than budgetary: both the baseline and this
    solver are fixpoint iterations, so neither improves with more time. What this one
    has that the baseline does not is a *template* — it recognises five gates at once
    as a Hadamard-conjugated CX and collapses them to one, a rewrite no pairwise
    cancellation rule can reach.
    """
    gates = commutation_optimise([list(row) for row in instance.circuit.tolist()])
    for _ in range(STRONGER_MAX_PASSES):
        rewritten = _undo_hadamard_sandwich(gates)
        if rewritten is None:
            break
        gates = commutation_optimise(rewritten)
    if not gates:
        return instance.circuit.copy()
    return np.array(gates, dtype=np.int64)
