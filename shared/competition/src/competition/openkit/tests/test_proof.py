"""Tests for the two-stage proof-certified archetype.

A fake certifier stands in for a real kernel: no Lean or Rocq toolchain is installed in
this workspace, and the point of these tests is the staging and screening logic, which
is toolchain-independent.
"""

import pytest

from competition.openkit.proof import (
    DEFAULT_AXIOM_ALLOWLIST,
    Certification,
    Certifier,
    ProofChallenge,
    check_axioms,
    proof_size_bytes,
    screen_artifact,
)


class FakeCertifier(Certifier):
    toolchain = "fake-lean-4.15.0"

    def __init__(self, accept=True, axioms=DEFAULT_AXIOM_ALLOWLIST, reason=""):
        self._accept, self._axioms, self._reason = accept, tuple(axioms), reason

    def certify(self, artifact, statement):
        if not self._accept:
            return Certification.reject(self._reason or "elaboration failed")
        return Certification(accepted=True, axioms=self._axioms)

    def axioms_of(self, artifact, declaration):
        return self._axioms


class SizeGolf(ProofChallenge):
    name = "size_golf"
    summary = "Smallest proof of the statement"
    provenance = "test fixture"
    statement = "theorem target : 1 + 1 = 2"

    def measure(self, artifact, certification):
        return proof_size_bytes(artifact)


GOOD = "theorem target : 1 + 1 = 2 := by decide\n"


# --- screening -----------------------------------------------------------------

@pytest.mark.parametrize(
    "token",
    ["sorry", "native_decide", "sorryAx", "admit", "Admitted", "Lean.ofReduceBool"],
)
def test_screen_catches_kernel_bypass_tokens(token):
    result = screen_artifact(f"theorem target : True := by {token}\n")
    assert not result.passed and token in result.hits


def test_screen_ignores_tokens_inside_comments():
    """A proof may discuss the rules without being rejected for it."""
    assert screen_artifact("-- we are not allowed to use sorry here\n" + GOOD).passed
    assert screen_artifact("/- sorry and native_decide are banned -/\n" + GOOD).passed
    assert screen_artifact("(* admit is the Rocq spelling *)\n" + GOOD).passed


def test_screen_ignores_tokens_inside_strings():
    assert screen_artifact('def msg : String := "sorry"\n' + GOOD).passed


def test_screen_does_not_fire_on_substrings():
    """`notsorry` and `sorrowful` are not `sorry`."""
    assert screen_artifact("def notsorry := 1\ndef sorrowful := 2\n" + GOOD).passed


def test_screen_passes_a_clean_proof():
    assert screen_artifact(GOOD).passed


# --- axioms --------------------------------------------------------------------

def test_standard_classical_axioms_are_allowed():
    assert check_axioms(("propext", "Classical.choice", "Quot.sound")).feasible


def test_a_planted_axiom_is_rejected():
    """`axiom cheat : False` makes anything provable and the kernel accepts it."""
    verdict = check_axioms(("propext", "cheat"))
    assert not verdict.feasible and "cheat" in verdict.reason


def test_sorryax_is_caught_even_when_the_file_is_clean():
    """The transitive case: importing a lemma that itself used `sorry`.

    Textual screening cannot see this — the submitted file contains no forbidden token.
    Only the axiom closure reveals it, which is why the axiom check is the real gate.
    """
    clean = screen_artifact("theorem target : 1 + 1 = 2 := by exact helper_lemma\n")
    assert clean.passed
    assert not check_axioms(("propext", "sorryAx")).feasible


# --- staging -------------------------------------------------------------------

def test_accepted_proof_is_measured():
    objective, verdict = SizeGolf().evaluate(GOOD, FakeCertifier())
    assert verdict.feasible and objective > 0


def test_kernel_rejection_is_never_measured():
    objective, verdict = SizeGolf().evaluate(
        GOOD, FakeCertifier(accept=False, reason="unknown identifier")
    )
    assert objective is None and not verdict.feasible


def test_a_tiny_proof_with_sorry_never_reaches_the_objective():
    """The headline exploit: optimise the objective by not proving anything.

    A one-token `sorry` is the smallest possible artifact and would win proof-size golf
    outright if the stages were collapsed.
    """
    objective, verdict = SizeGolf().evaluate("theorem target := sorry", FakeCertifier())
    assert objective is None and not verdict.feasible
    assert "bypass the kernel" in verdict.reason


def test_a_proof_with_a_planted_axiom_never_reaches_the_objective():
    objective, verdict = SizeGolf().evaluate(
        GOOD, FakeCertifier(axioms=("propext", "myCheatAxiom"))
    )
    assert objective is None and not verdict.feasible
    assert "myCheatAxiom" in verdict.reason


def test_objective_ignores_comments_and_whitespace():
    """Formatting is not the competition; a miner neither gains nor loses by it."""
    terse = "theorem target : 1 + 1 = 2 := by decide"
    padded = "-- a careful explanation\n\n\ntheorem target : 1 + 1 = 2    :=   by decide\n\n"
    assert proof_size_bytes(terse) == pytest.approx(proof_size_bytes(padded), abs=2.0)
