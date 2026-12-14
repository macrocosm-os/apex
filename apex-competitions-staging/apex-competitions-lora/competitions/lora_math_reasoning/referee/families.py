"""Task generators and graders for `lora_math_reasoning`. Referee image only.

Five generators that share no machinery: chained linear systems, iterated modular maps,
constrained counting, rational-equation chains and second-order recurrences. Every one
is *composed*: the answer to step k is a parameter of step k+1, so the depth parameter
buys real multi-step work rather than bigger numbers.

Ground truth is computed, never looked up. Every problem is produced by running the
computation forward, so the answer is correct by construction and there is no reference
solver to disagree with.

Grading is exact on the final value. The model is asked to end with `ANSWER: <value>`;
if that marker is absent the last number in the completion is taken instead, so a
correct answer wrapped in prose still counts and the measurement is of arithmetic rather
than of obedience.
"""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Any, Callable

SYSTEM = (
    "You are a careful mathematician. Work the problem through step by step, then end "
    "your reply with a line of the form 'ANSWER: <value>' giving only the final value."
)

MAX_NEW_TOKENS = 512


# --------------------------------------------------------------------------- grading


def _last_number(text: str) -> Fraction | None:
    matches = re.findall(r"-?\d+\s*/\s*-?\d+|-?\d+", text.replace(",", ""))
    if not matches:
        return None
    raw = matches[-1].replace(" ", "")
    try:
        return Fraction(raw)
    except (ValueError, ZeroDivisionError):
        return None


def _extract(text: str) -> Fraction | None:
    if not isinstance(text, str):
        return None
    marked = re.split(r"ANSWER\s*:", text, flags=re.IGNORECASE)
    if len(marked) > 1:
        value = _last_number(marked[-1].splitlines()[0] if marked[-1].strip() else marked[-1])
        if value is not None:
            return value
    return _last_number(text)


def _checker(expected: Fraction) -> Callable[[str], bool]:
    def check(text: str) -> bool:
        got = _extract(text)
        return got is not None and got == expected

    return check


# --------------------------------------------------------------------------- families


def _linear_system(rng, depth: int) -> tuple[str, Fraction]:
    """A chain of 2x2 integer systems; each solution seeds the next system's constants."""
    carry = rng.randrange(1, 6)
    lines = [
        "Solve each system in order. The value carried forward from one system becomes a "
        "constant in the next, exactly as stated."
    ]
    for step in range(depth):
        a, b, c, d = (rng.randrange(1, 6) for _ in range(4))
        while a * d - b * c == 0:
            a, b, c, d = (rng.randrange(1, 6) for _ in range(4))
        x = rng.randrange(-6, 7)
        y = rng.randrange(-6, 7)
        e = a * x + b * y + carry
        f = c * x + d * y - carry
        lines.append(
            f"System {step + 1}: {a}x + {b}y = {e} - k and {c}x + {d}y = {f} + k, where k = {carry}. "
            f"Carry forward the value of {'x' if step % 2 == 0 else 'y'}."
        )
        carry = x if step % 2 == 0 else y
    lines.append("Report the final carried value.")
    return "\n".join(lines), Fraction(carry)


def _modular_map(rng, depth: int) -> tuple[str, Fraction]:
    """An iterated affine map over several different moduli."""
    value = rng.randrange(2, 30)
    lines = [f"Start with x = {value}. Apply each step in order, using the result of the previous step."]
    for step in range(depth):
        a = rng.randrange(2, 12)
        b = rng.randrange(1, 40)
        m = rng.choice([17, 23, 29, 31, 37, 41, 43])
        power = rng.choice([1, 1, 2, 3])
        if power == 1:
            lines.append(f"Step {step + 1}: replace x with ({a}x + {b}) mod {m}.")
            value = (a * value + b) % m
        else:
            lines.append(f"Step {step + 1}: replace x with ({a} * x^{power} + {b}) mod {m}.")
            value = (a * pow(value, power) + b) % m
    lines.append("Report the final value of x.")
    return "\n".join(lines), Fraction(value)


def _count_strings(length: int, alphabet: int, forbidden_doubles: int) -> int:
    """Strings over `alphabet` letters of the given length with no two consecutive letters
    drawn from the first `forbidden_doubles` letters. Counted by dynamic programming."""
    if length <= 0:
        return 1
    # state: last letter was restricted (0/1)
    restricted, free = forbidden_doubles, alphabet - forbidden_doubles
    ends_restricted, ends_free = restricted, free
    for _ in range(length - 1):
        new_restricted = ends_free * restricted
        new_free = (ends_restricted + ends_free) * free
        ends_restricted, ends_free = new_restricted, new_free
    return ends_restricted + ends_free


def _counting(rng, depth: int) -> tuple[str, Fraction]:
    """A chain of constrained-string counts; each count sets the next one's length."""
    length = rng.randrange(3, 6)
    lines = ["Answer each count in order. Each count's answer sets a parameter of the next one."]
    value = length
    for step in range(depth):
        alphabet = rng.randrange(3, 6)
        forbidden = rng.randrange(1, alphabet)
        length = 2 + (value % 5)
        count = _count_strings(length, alphabet, forbidden)
        first = ", ".join(chr(ord("A") + i) for i in range(forbidden))
        lines.append(
            f"Count {step + 1}: strings of length {length} over an alphabet of {alphabet} letters "
            f"(A onwards) in which no two adjacent letters are both drawn from {{{first}}}. "
            f"Call this answer c{step + 1}."
        )
        value = count
        lines.append(f"  Then set the next length to 2 + (c{step + 1} mod 5).")
    lines.append(f"Report c{depth}.")
    return "\n".join(lines), Fraction(value)


def _rational_chain(rng, depth: int) -> tuple[str, Fraction]:
    """A chain of linear equations over the rationals; the solution stays a fraction."""
    value = Fraction(rng.randrange(1, 9), rng.randrange(1, 7))
    lines = [f"Start with t = {value.numerator}/{value.denominator}. Apply each equation in order."]
    for step in range(depth):
        p = rng.randrange(1, 9)
        q = rng.randrange(1, 9)
        r = rng.randrange(1, 9)
        lines.append(f"Step {step + 1}: solve {p}u + {q} = {r}t for u, then set t = u.")
        value = Fraction(r * value - q, p)
    lines.append("Report the final value of t as a reduced fraction p/q, or as an integer if it is one.")
    return "\n".join(lines), value


def _recurrence(rng, depth: int) -> tuple[str, Fraction]:
    """A second-order linear recurrence, re-seeded at each step from the previous value."""
    a0, a1 = rng.randrange(1, 6), rng.randrange(1, 6)
    modulus = rng.choice([97, 101, 103, 107])
    lines = [
        f"All arithmetic below is modulo {modulus}. "
        f"Begin with a(0) = {a0} and a(1) = {a1}."
    ]
    value = a1
    previous = a0
    for step in range(depth):
        p = rng.randrange(1, 6)
        q = rng.randrange(1, 6)
        n = rng.randrange(3, 7)
        lines.append(
            f"Stage {step + 1}: for n >= 2, a(n) = ({p} * a(n-1) + {q} * a(n-2)) mod {modulus}. "
            f"Compute a({n}), then restart the sequence with a(0) = a({n}) and a(1) = ({value} + {step + 1}) mod {modulus}."
        )
        x0, x1 = previous, value
        for _ in range(n - 1):
            x0, x1 = x1, (p * x1 + q * x0) % modulus
        previous, value = x1, (value + step + 1) % modulus
    lines.append("Report the value of a(0) of the sequence you would start next.")
    return "\n".join(lines), Fraction(previous)


FAMILIES: dict[str, Callable[[Any, int], tuple[str, Fraction]]] = {
    "linear_system": _linear_system,
    "modular_map": _modular_map,
    "counting": _counting,
    "rational_chain": _rational_chain,
    "recurrence": _recurrence,
}


def build(family: str, rng, depth: int) -> tuple[list[dict[str, str]], Callable[[str], bool]]:
    messages, _answer, check = build_with_answer(family, rng, depth)
    return messages, check


def build_with_answer(family: str, rng, depth: int):
    """As `build`, but also returns the correct value — for `tests/run_local.py` only."""
    body, answer = FAMILIES[family](rng, max(1, int(depth)))
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": body}]
    formatted = str(answer) if answer.denominator != 1 else str(answer.numerator)
    return messages, formatted, _checker(answer)


__all__ = ["FAMILIES", "MAX_NEW_TOKENS", "build", "build_with_answer"]
