"""Tests for the quantum circuit compilation competition.

Runs under pytest, and also standalone
(`python -m competition.quantum_circuit_compilation.tests.test_challenge`) so the
competition's Docker image can execute it without pytest installed.
"""

from __future__ import annotations

import numpy as np

from ...openkit.rng import instance_seed
from ..challenge import (
    CX_GATE,
    GATE_NAMES,
    H_GATE,
    S_GATE,
    SDG_GATE,
    T_GATE,
    UNITARY_TOLERANCE,
    X_GATE,
    Y_GATE,
    Z_GATE,
    QuantumCircuitCompilation,
    circuit_unitary,
    stronger_solver,
)

CHALLENGE = QuantumCircuitCompilation()
TRACK = CHALLENGE.tracks[0]


def _instance(track=TRACK, nonce=0):
    return CHALLENGE.generate_instance(instance_seed(4242, track.name, nonce), track)


def test_instance_is_deterministic():
    first, second = _instance(), _instance()
    assert np.array_equal(first.circuit, second.circuit)
    assert np.allclose(first.target, second.target)


def test_tracks_are_distinct():
    shapes = {(t.params["qubits"], t.params["target_length"]) for t in CHALLENGE.tracks}
    assert len(shapes) == len(CHALLENGE.tracks) == 3


def test_shipped_circuit_implements_the_target():
    for track in CHALLENGE.tracks:
        instance = _instance(track)
        assert instance.circuit.shape == (track.params["target_length"], 3)
        assert CHALLENGE.verify(instance, instance.circuit).feasible


def test_target_is_unitary():
    for track in CHALLENGE.tracks:
        instance = _instance(track)
        dimension = 1 << instance.num_qubits
        product = instance.target.conj().T @ instance.target
        assert np.allclose(product, np.eye(dimension), atol=1e-10)


def test_global_phase_is_forgiven_but_nothing_else_is():
    """Y == i * X Z, so appending `Y X Z` changes the unitary by a global phase only."""
    instance = _instance()
    qubit = int(instance.circuit[0][1])
    tail = np.array(
        [[Y_GATE, qubit, qubit], [X_GATE, qubit, qubit], [Z_GATE, qubit, qubit]],
        dtype=np.int64,
    )
    assert CHALLENGE.verify(instance, np.vstack([instance.circuit, tail])).feasible

    # Dropping a single gate is not a phase change, so it must be rejected.
    truncated = instance.circuit[:-1]
    assert not CHALLENGE.verify(instance, truncated).feasible


def test_hadamard_conjugation_reverses_a_cx():
    """The identity the reference solver's template rewrite relies on, checked exactly."""
    forward = circuit_unitary([[CX_GATE, 0, 1]], 2)
    sandwich = circuit_unitary(
        [[H_GATE, 0, 0], [H_GATE, 1, 1], [CX_GATE, 1, 0], [H_GATE, 0, 0], [H_GATE, 1, 1]], 2
    )
    assert np.allclose(forward, sandwich, atol=UNITARY_TOLERANCE)


def test_one_qubit_merge_rules_hold_exactly():
    pairs = (
        ([[T_GATE, 0, 0], [T_GATE, 0, 0]], [[S_GATE, 0, 0]]),
        ([[S_GATE, 0, 0], [S_GATE, 0, 0]], [[Z_GATE, 0, 0]]),
        ([[S_GATE, 0, 0], [SDG_GATE, 0, 0]], []),
        ([[H_GATE, 0, 0], [Z_GATE, 0, 0], [H_GATE, 0, 0]], [[X_GATE, 0, 0]]),
    )
    for left, right in pairs:
        assert np.allclose(circuit_unitary(left, 1), circuit_unitary(right, 1), atol=1e-12)


def test_baseline_is_feasible_and_shorter_than_the_given_circuit():
    for track in CHALLENGE.tracks:
        instance = _instance(track)
        base = CHALLENGE.baseline(instance)
        assert CHALLENGE.verify(instance, base).feasible
        assert CHALLENGE.score(instance, base) < instance.length


def test_stronger_solver_is_feasible_and_beats_the_baseline_on_average():
    for track in CHALLENGE.tracks:
        gains = []
        for nonce in range(3):
            instance = _instance(track, nonce)
            strong = stronger_solver(instance)
            verdict = CHALLENGE.verify(instance, strong)
            assert verdict.feasible, verdict.reason
            base_score = CHALLENGE.score(instance, CHALLENGE.baseline(instance))
            gains.append((base_score - CHALLENGE.score(instance, strong)) / base_score)
        assert sum(gains) / len(gains) > 0.0


def test_reordering_gates_breaks_the_unitary():
    """The audit's `random_baseline` adversary shuffles rows; it must not stay feasible."""
    instance = _instance()
    base = CHALLENGE.baseline(instance)
    shuffled = base[::-1].copy()
    if not np.array_equal(shuffled, base):
        assert not CHALLENGE.verify(instance, shuffled).feasible


def test_verifier_rejects_malformed_input_without_raising():
    instance = _instance()
    hostile = [
        None,
        "not a solution",
        0,
        [],
        {"not": "a solution"},
        (i for i in range(10)),
        [[1, 2], [3], [4, 5, 6]],
        np.zeros((3, 3, 3)),
        np.array(5),
        np.zeros((4, 4), dtype=np.int64),
        np.full((4, 3), np.nan),
        np.full((4, 3), np.inf),
        np.full((4, 3), 0.5),
        np.zeros((0, 3), dtype=np.int64),
        np.ones((4, 3), dtype="timedelta64[s]"),
        np.ones((4, 3), dtype="datetime64[D]"),
        np.ones((4, 3), dtype=np.complex128),
        np.full((4, 3), np.iinfo(np.uint64).max, dtype=np.uint64),
        np.full((4, 3), -1, dtype=np.int64),
        np.full((4, 3), 99, dtype=np.int64),
        np.zeros((10_000, 3), dtype=np.int64),
        np.array([[object()] * 3], dtype=object),
    ]
    for payload in hostile:
        verdict = CHALLENGE.verify(instance, payload)
        assert not verdict.feasible, payload


def test_cx_with_equal_control_and_target_is_rejected():
    instance = _instance()
    verdict = CHALLENGE.verify(instance, np.array([[CX_GATE, 1, 1]], dtype=np.int64))
    assert not verdict.feasible


def _run() -> None:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all tests passed")


if __name__ == "__main__":
    _run()
