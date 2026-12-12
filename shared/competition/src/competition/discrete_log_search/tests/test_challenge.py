"""Tests for the discrete logarithm search competition.

Runs under pytest, and also standalone
(`python -m competition.discrete_log_search.tests.test_challenge`) so the competition's
Docker image can execute it without pytest installed.

The isolation tests at the bottom are the ones that matter most. This competition's
scoring was once bypassable end to end — a submission read the modulus off the oracle,
solved off the books, was charged nothing and scored 1.000 against the honest baseline's
0.500. The fix was to move the group into another process, and these tests are what keep
it moved: they assert the secret is unreachable, that the count cannot be reset, and that
verification cannot be turned into a free guess.
"""

from __future__ import annotations

import gc

from ...openkit.remote import BudgetExceeded, RemoteOracleError
from ...openkit.rng import instance_seed
from ..challenge import DiscreteLogSearch, stronger_solver
from ..group import GroupBackend, operation_cost

CHALLENGE = DiscreteLogSearch()
TRACK = CHALLENGE.tracks[0]
SEED = instance_seed(4242, TRACK.name, 0)


def _instance():
    return CHALLENGE.generate_instance(SEED, TRACK)


def _truth(track=TRACK, seed=SEED) -> GroupBackend:
    """The real group, built here on purpose, so a test can know what to look for."""
    return GroupBackend(
        seed, tuple(int(b) for b in track.params["factor_bits"]), int(track.params["cofactor_bits"])
    )


def _reachable_ints(root) -> set[int]:
    """Every integer reachable from `root` by following references.

    This is the submission's view: whatever it can walk to from the instance it was
    handed. `gc.get_objects()` is deliberately not used — CPython does not track plain
    integers, so it would return an empty answer and prove nothing.
    """
    seen: set[int] = set()
    found: set[int] = set()
    stack = [root]
    while stack:
        item = stack.pop()
        if id(item) in seen or len(seen) > 400_000:
            continue
        seen.add(id(item))
        if isinstance(item, int) and not isinstance(item, bool):
            found.add(item)
        if isinstance(item, (str, bytes, bytearray)):
            continue
        stack.extend(gc.get_referents(item))
    return found


# ---------------------------------------------------------------- well-formedness


def test_instance_is_deterministic():
    first, second = _instance(), _instance()
    assert first.order == second.order
    assert first.order_factors == second.order_factors
    # Oracles compare by what they are, not by whether either has been started.
    assert first.oracle == second.oracle


def test_group_is_well_formed():
    """Checked against a locally built copy of the group, not by peeking at the oracle."""
    instance = _instance()
    product = 1
    for factor in instance.order_factors:
        product *= factor
    assert product == instance.order

    truth = _truth()
    assert truth.verifies(0) is False
    # g must have order exactly `order`, or the walk searches the wrong space.
    assert pow(truth._g, instance.order, truth._p) == 1
    for factor in instance.order_factors:
        assert pow(truth._g, instance.order // factor, truth._p) != 1


def test_tracks_are_distinct():
    tracks = CHALLENGE.tracks
    assert len({t.name for t in tracks}) == len(tracks) == 3
    assert len({tuple(t.params["factor_bits"]) for t in tracks}) == 3
    # One track must need the smooth-order decomposition rather than a single walk.
    assert any(len(t.params["factor_bits"]) > 1 for t in tracks)


# ---------------------------------------------------------------- scoring contract


def test_baseline_solves_and_verifies():
    instance = _instance()
    answer = CHALLENGE.baseline(instance)
    assert CHALLENGE.verify(instance, answer).feasible
    ops = CHALLENGE.score(instance, answer)
    assert 0 < ops <= instance.budget


def test_baseline_and_submission_are_counted_separately():
    """The referee scores the baseline first; that must not consume the submission's run."""
    instance = _instance()
    CHALLENGE.baseline(instance)
    base_ops = CHALLENGE.score(instance, 0)
    assert base_ops > 0
    # The submission's own oracle is untouched and still has its full budget.
    assert instance.oracle.ops == 0
    answer = stronger_solver(instance)
    assert CHALLENGE.verify(instance, answer).feasible
    mine = CHALLENGE.score(instance, answer)
    assert 0 < mine <= instance.budget


def test_a_wrong_logarithm_is_infeasible_not_merely_cheap():
    """The cheapest answer must not be a wrong one."""
    instance = _instance()
    truth = CHALLENGE.baseline(instance)
    CHALLENGE.score(instance, truth)
    wrong = (int(truth) + 1) % instance.order
    verdict = CHALLENGE.verify(instance, wrong)
    assert not verdict.feasible
    assert "does not verify" in verdict.reason


def test_budget_is_enforced():
    instance = _instance()
    oracle = instance.oracle
    element = oracle.generator()
    try:
        for _ in range(instance.budget + 10):
            element = oracle.mul(element, oracle.target())
    except BudgetExceeded:
        return
    raise AssertionError("oracle let a solver run past its budget")


def test_power_is_charged_like_square_and_multiply():
    """Routing an exponentiation through the oracle is neither a discount nor a penalty."""
    assert operation_cost("mul", ()) == 1
    assert operation_cost("square", ()) == 1
    charged = operation_cost("power", (0, 2**10))
    assert 10 <= charged <= 24

    instance = _instance()
    oracle = instance.oracle
    before = oracle.ops
    oracle.power(oracle.generator(), 2**10)
    assert 10 <= oracle.ops - before <= 24


def test_stronger_solver_beats_baseline_on_average():
    gains = []
    for nonce in range(3):
        instance = CHALLENGE.generate_instance(instance_seed(99, TRACK.name, nonce), TRACK)
        CHALLENGE.baseline(instance)
        base_ops = CHALLENGE.score(instance, 0)
        answer = stronger_solver(instance)
        assert CHALLENGE.verify(instance, answer).feasible
        strong_ops = CHALLENGE.score(instance, 0)
        gains.append((base_ops - strong_ops) / base_ops)
    assert sum(gains) / len(gains) > 0.05


# ---------------------------------------------------------------- isolation


def test_the_modulus_is_not_reachable_from_the_instance():
    """The exploit that blocked this competition, asserted closed.

    A submission gets the instance and nothing else. If the modulus, the generator or
    the target can be reached from it, the submission can solve the logarithm directly
    and be charged nothing — which is exactly what used to happen.
    """
    instance = _instance()
    instance.oracle.generator()  # force the child up, so the channel is live
    truth = _truth()
    reachable = _reachable_ints(instance)
    assert truth._p not in reachable, "the modulus is reachable: the oracle is bypassable"
    assert truth._g not in reachable
    assert truth._h not in reachable


def test_the_oracle_exposes_no_private_group_state():
    instance = _instance()
    for attribute in ("_p", "_q", "_g", "_h", "_key", "_values"):
        assert not hasattr(instance.oracle, attribute)


def test_sealing_early_forfeits_the_instance():
    """Freezing the count at zero must cost the submission its access to the group."""
    instance = _instance()
    ops, verified = instance.oracle.seal(0)
    assert ops == 0
    assert verified is False
    try:
        instance.oracle.generator()
    except RemoteOracleError:
        return
    raise AssertionError("a sealed oracle still served a group operation")


def test_verification_cannot_be_used_as_a_free_guess():
    """Seal is one-shot, so guessing costs the instance rather than nothing."""
    instance = _instance()
    first = instance.oracle.seal(1)
    for guess in range(2, 50):
        assert instance.oracle.seal(guess) == first, "seal answered a second guess"


def test_a_submission_cannot_reset_its_own_count():
    instance = _instance()
    oracle = instance.oracle
    element = oracle.generator()
    for _ in range(100):
        element = oracle.square(element)
    spent = oracle.ops
    assert spent >= 100
    # Nothing a submission can reach lowers the number the child is holding.
    assert oracle.ops == spent
    ops, _ = oracle.seal(0)
    assert ops == spent


if __name__ == "__main__":  # pragma: no cover - standalone path for the Docker image
    import sys

    failures = 0
    for name, function in sorted(globals().items()):
        if not name.startswith("test_") or not callable(function):
            continue
        try:
            function()
            print(f"ok   {name}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    sys.exit(1 if failures else 0)
