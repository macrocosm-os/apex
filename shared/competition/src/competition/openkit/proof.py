"""Two-stage proof-certified competitions: the kernel gates, then the objective ranks.

This is the archetype behind twelve of Yukon's twenty-three challenges and the Riemann
Hypothesis competition already in our pipeline. It is the largest single block of
competitions in the registry and the one platform feature that unblocks the most.

The shape differs fundamentally from the scalar competitions the rest of openkit serves.
There, a submission is scored on a number. Here a submission is a *proof artifact*, and
correctness is not a number at all — a proof assistant's kernel either accepts it or it
does not. Only once it is accepted does a scalar objective rank it: proof size, prover
cycles, gate count, a step bound.

So scoring is two stages, and they must stay separate:

    stage 1  certify   the kernel accepts the artifact, and the artifact proves the
                       competition's statement rather than a weaker one   (pass / fail)
    stage 2  measure   a scalar objective read off the certified artifact  (ranked)

Collapsing them is the mistake to avoid. A submission that optimises the objective while
failing certification must score nothing, not a little — otherwise the competition pays
for small wrong proofs.

STATUS: the abstraction and the screener are implemented and tested here. They have NOT
been exercised against a real Lean or Rocq kernel, because no toolchain is installed in
this workspace. `Certifier` is the seam where one plugs in; everything above it is
toolchain-agnostic and applies equally to Rocq, or to any future certifier.
"""

from __future__ import annotations

import abc
import re
from dataclasses import dataclass, field
from typing import Any

from .challenge import Verdict

#: Tokens that let a proof short-circuit the kernel. This list is the heart of the
#: archetype's exploit surface: each one produces an artifact the kernel will happily
#: accept while proving nothing of what the competition asked.
#:
#: `sorry`          an explicit hole. The kernel accepts the file and emits a warning
#:                  nobody reads; the theorem is unproved.
#: `sorryAx`        the axiom `sorry` elaborates to. Catches a proof that imports a
#:                  lemma which itself used `sorry`, which textual screening alone
#:                  cannot see — this is why the axiom check below is the real defence.
#: `native_decide`  defers the decision to compiled native code, trusting the compiler
#:                  and the runtime rather than the kernel. A standing soundness escape
#:                  hatch; several unsoundness bugs have been demonstrated through it.
#: `Lean.ofReduceBool` / `Lean.trustCompiler`  the axioms `native_decide` adds.
#: `admit` / `Admitted`  the Rocq equivalents of `sorry`.
FORBIDDEN_TOKENS = (
    "sorry",
    "sorryAx",
    "native_decide",
    "Lean.ofReduceBool",
    "Lean.trustCompiler",
    "admit",
    "Admitted",
)

#: Axioms a proof may legitimately depend on. These three are the standard foundation of
#: classical mathematics in Lean's Mathlib and carry no soundness risk. ANY other axiom
#: in a submission's dependency closure is a hole: a miner can `axiom cheat : False` and
#: derive the theorem in one line.
DEFAULT_AXIOM_ALLOWLIST = (
    "propext",
    "Classical.choice",
    "Quot.sound",
)


@dataclass
class Certification:
    """The kernel's verdict on one artifact, plus what it depended on."""

    accepted: bool
    reason: str = ""
    axioms: tuple[str, ...] = ()
    elaboration_seconds: float = 0.0
    kernel_output: str = ""

    @staticmethod
    def reject(reason: str, output: str = "") -> "Certification":
        return Certification(accepted=False, reason=reason, kernel_output=output)


class Certifier(abc.ABC):
    """Runs a proof assistant over an artifact. The seam where a toolchain plugs in.

    Implementations are expected to be expensive — a cold Mathlib elaboration is minutes,
    not the sub-second budget the scalar referee assumes. That cost is why proof-certified
    competitions need their own evaluation lane with a longer referee timeout, more
    memory, and a prebuilt toolchain image, rather than the 2-core scalar sandbox.
    """

    #: Human-readable toolchain identity, pinned per competition. A proof that checks
    #: under one Mathlib revision may not under another, so the round must pin it or the
    #: leaderboard silently reshuffles when the image is rebuilt.
    toolchain: str

    @abc.abstractmethod
    def certify(self, artifact: str, statement: str) -> Certification:
        """Elaborate `artifact` and confirm it proves `statement`.

        Must confirm the artifact proves the *competition's* statement, not merely that
        the file compiles. A file full of valid lemmas that never mentions the target
        theorem compiles perfectly and proves nothing we asked for.
        """

    @abc.abstractmethod
    def axioms_of(self, artifact: str, declaration: str) -> tuple[str, ...]:
        """Return the axiom dependency closure of one declaration (`#print axioms`)."""


@dataclass
class ScreenResult:
    """Outcome of the cheap pre-kernel screen."""

    passed: bool
    reason: str = ""
    hits: list[str] = field(default_factory=list)


def screen_artifact(artifact: str, forbidden: tuple[str, ...] = FORBIDDEN_TOKENS) -> ScreenResult:
    """Cheap textual screen, run before the kernel.

    This exists to save kernel time, NOT to establish soundness. It is trivially evaded —
    a miner can define `sorry` under another name, or import a lemma that used it — and
    the real defence is the axiom check after elaboration. Screening first simply avoids
    spending minutes of Mathlib elaboration on a submission with `sorry` on line three.

    Matching is on word boundaries so an identifier like `notsorry` or a comment
    mentioning the word in passing does not trip it. Comments and string literals are
    stripped first, so a submission cannot be rejected for discussing the rule, and
    cannot hide a token inside a docstring either.
    """
    stripped = _strip_comments_and_strings(artifact)
    hits = [
        token
        for token in forbidden
        if re.search(rf"(?<![A-Za-z0-9_.]){re.escape(token)}(?![A-Za-z0-9_])", stripped)
    ]
    if hits:
        return ScreenResult(
            passed=False,
            reason=(
                f"artifact contains {', '.join(sorted(set(hits)))}, which lets a proof "
                f"bypass the kernel"
            ),
            hits=sorted(set(hits)),
        )
    return ScreenResult(passed=True)


def _strip_comments_and_strings(source: str) -> str:
    """Remove Lean/Rocq comments and string literals before token screening."""
    source = re.sub(r"/-.*?-/", " ", source, flags=re.DOTALL)  # Lean block, Rocq (* *) below
    source = re.sub(r"\(\*.*?\*\)", " ", source, flags=re.DOTALL)
    source = re.sub(r"--[^\n]*", " ", source)
    source = re.sub(r'"(?:[^"\\]|\\.)*"', '""', source)
    return source


def check_axioms(
    axioms: tuple[str, ...], allowlist: tuple[str, ...] = DEFAULT_AXIOM_ALLOWLIST
) -> Verdict:
    """Reject a proof depending on any axiom outside the allowlist.

    This is the real soundness gate, and it is the one check in this module that cannot
    be evaded by renaming. `axiom cheat : False` makes any theorem provable in one line,
    and the kernel accepts it without complaint — the proof is valid *relative to* the
    axiom. Only inspecting the dependency closure catches it, and it catches the
    transitive case textual screening cannot: a proof importing a lemma that itself used
    `sorry` depends on `sorryAx`, which shows up here even though the submitted file is
    clean.
    """
    unexpected = [a for a in axioms if a not in allowlist]
    if unexpected:
        return Verdict.reject(
            f"proof depends on axioms outside the allowlist: {', '.join(sorted(unexpected))}. "
            f"Permitted: {', '.join(allowlist)}."
        )
    return Verdict.ok()


class ProofChallenge(abc.ABC):
    """A competition whose submission is a proof artifact.

    The competition fixes the statement; the miner supplies only the proof. That split is
    what makes submissions comparable, and it closes the archetype's other main exploit —
    a submission that proves a weaker theorem than intended and reports an excellent
    objective against it.
    """

    name: str
    summary: str
    provenance: str
    #: The theorem the artifact must prove, verbatim. Fixed by us, never by the miner.
    statement: str
    #: Lower is better for proof size, cycles, gate counts and step bounds — the usual case.
    higher_is_better: bool = False
    axiom_allowlist: tuple[str, ...] = DEFAULT_AXIOM_ALLOWLIST

    @abc.abstractmethod
    def measure(self, artifact: str, certification: Certification) -> float:
        """The scalar objective, read off an artifact the kernel has already accepted.

        Only ever called after certification succeeds, so it may assume a well-formed,
        accepted artifact.
        """

    def evaluate(self, artifact: str, certifier: Certifier) -> tuple[float | None, Verdict]:
        """Run both stages. Returns (objective, verdict); objective is None if gated.

        Order matters and is the point of the archetype: screen cheaply, then certify,
        then check axioms, and only then measure. A submission failing any earlier stage
        is never measured, so optimising the objective can never substitute for being
        correct.
        """
        screen = screen_artifact(artifact)
        if not screen.passed:
            return None, Verdict.reject(screen.reason)

        certification = certifier.certify(artifact, self.statement)
        if not certification.accepted:
            return None, Verdict.reject(f"kernel rejected the proof: {certification.reason}")

        axiom_verdict = check_axioms(certification.axioms, self.axiom_allowlist)
        if not axiom_verdict.feasible:
            return None, axiom_verdict

        return self.measure(artifact, certification), Verdict.ok()


def proof_size_bytes(artifact: str) -> float:
    """A default objective: the artifact's size in bytes.

    The 'proof golf' objective several Yukon challenges use. Measured on the submitted
    source after comments and whitespace are normalised away, so a miner neither gains
    by stripping comments nor loses by writing readable code — the competition is about
    the proof, not its formatting.
    """
    return float(len(re.sub(r"\s+", " ", _strip_comments_and_strings(artifact)).strip()))
