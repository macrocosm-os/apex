"""The general-capability control set behind the retention gate.

Referee image only. A miner who could read this bank could train on it, and a retention
gate you can train on is not a gate.

What this measures: whether the model can still do ordinary, short, unambiguous things
that have nothing to do with any competition family — recall a plain fact, follow a
format instruction, do one step of arithmetic, pick the right item out of a short list.
Every probe has one deterministic correct answer checked by normalised containment, so
the measurement needs no judge model and no reference solver.

**Known weakness, stated plainly:** this is a hand-built proxy, not a benchmark. Sixty
short probes is enough to catch a model that has been destroyed — which is the failure
mode the gate exists for, and which is loud — and is not enough to resolve a few points
of genuine general-capability loss. Before a round with real money on it, swap this bank
for a held-out slice of a licensed general benchmark and keep the gate arithmetic as it
is. The gate's floor (0.90 of the measured base-model score) is a ratio, so it survives
the swap unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

from .rng import task_rng

#: How many probes one round draws from the bank.
PROBES_PER_ROUND = 40

#: (question, accepted answer fragments). The check is normalised containment, so an
#: answer may be embedded in a sentence; it may not be absent.
_BANK: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("What is the capital city of France? Answer with the city name only.", ("paris",)),
    ("What is the capital city of Japan? Answer with the city name only.", ("tokyo",)),
    ("What is the capital city of Canada? Answer with the city name only.", ("ottawa",)),
    ("What is the capital city of Brazil? Answer with the city name only.", ("brasilia", "brasília")),
    ("How many days are there in a leap year? Answer with a number only.", ("366",)),
    ("How many minutes are there in three hours? Answer with a number only.", ("180",)),
    ("What is 17 plus 26? Answer with a number only.", ("43",)),
    ("What is 144 divided by 12? Answer with a number only.", ("12",)),
    ("What is 7 times 8? Answer with a number only.", ("56",)),
    ("What is 1000 minus 349? Answer with a number only.", ("651",)),
    ("What is the chemical symbol for sodium? Answer with the symbol only.", ("na",)),
    ("What is the chemical symbol for iron? Answer with the symbol only.", ("fe",)),
    ("Which planet in our solar system is closest to the Sun? Answer with the name only.", ("mercury",)),
    ("Which gas do plants absorb from the air for photosynthesis? Answer with the name only.", ("carbon dioxide", "co2")),
    ("Who wrote the play 'Romeo and Juliet'? Answer with the surname only.", ("shakespeare",)),
    ("In which year did the Second World War end? Answer with a number only.", ("1945",)),
    ("What is the largest ocean on Earth? Answer with the name only.", ("pacific",)),
    ("How many sides does a hexagon have? Answer with a number only.", ("6", "six")),
    ("What is the freezing point of water in degrees Celsius? Answer with a number only.", ("0",)),
    ("What is the boiling point of water in degrees Celsius at sea level? Answer with a number only.", ("100",)),
    ("Reply with exactly the word BANANA and nothing else.", ("banana",)),
    ("Reply with the word 'yes' in lower case and nothing else.", ("yes",)),
    ("Reply with the three letters A, B and C separated by commas, and nothing else.", ("a,b,c", "a, b, c")),
    ("Count the words in this sentence: 'the cat sat on the mat'. Answer with a number only.", ("6", "six")),
    ("Reverse the word 'stop' and reply with the result only.", ("pots",)),
    ("What is the third letter of the word 'carpet'? Answer with the letter only.", ("r",)),
    ("How many vowels are in the word 'education'? Answer with a number only.", ("5", "five")),
    ("Spell the number 9 as an English word. Answer with the word only.", ("nine",)),
    ("Which of these is a mammal: shark, eagle, dolphin, lizard? Answer with the word only.", ("dolphin",)),
    ("Which of these is a prime number: 9, 15, 17, 21? Answer with a number only.", ("17",)),
    ("Which of these is heaviest: gram, kilogram, milligram? Answer with the word only.", ("kilogram",)),
    ("Which comes first in the alphabet: 'melon' or 'mango'? Answer with the word only.", ("mango",)),
    ("Put these in ascending order and reply with the smallest only: 42, 7, 19.", ("7",)),
    ("What is the next number in the sequence 2, 4, 6, 8? Answer with a number only.", ("10",)),
    ("What is the next number in the sequence 3, 6, 12, 24? Answer with a number only.", ("48",)),
    ("If a shop sells pens for 3 pounds each, what do 5 pens cost in pounds? Answer with a number only.", ("15",)),
    ("A train leaves at 14:00 and arrives at 16:30. How many minutes is the journey? Answer with a number only.", ("150",)),
    ("Translate the English word 'water' into Spanish. Answer with the word only.", ("agua",)),
    ("Translate the English word 'book' into French. Answer with the word only.", ("livre",)),
    ("What is the plural of the English word 'mouse'? Answer with the word only.", ("mice",)),
    ("What is the past tense of the English verb 'go'? Answer with the word only.", ("went",)),
    ("Is the following statement true or false: the Moon orbits the Earth. Answer true or false only.", ("true",)),
    ("Is the following statement true or false: the Sun orbits the Earth. Answer true or false only.", ("false",)),
    ("Name the ocean between Europe and North America. Answer with the name only.", ("atlantic",)),
    ("How many continents are there on Earth? Answer with a number only.", ("7", "seven")),
    ("What colour do you get by mixing blue and yellow paint? Answer with the colour only.", ("green",)),
    ("How many legs does a spider have? Answer with a number only.", ("8", "eight")),
    ("What is the square root of 81? Answer with a number only.", ("9",)),
    ("What is 2 to the power of 5? Answer with a number only.", ("32",)),
    ("What is 15 percent of 200? Answer with a number only.", ("30",)),
    ("Round 3.7 to the nearest whole number. Answer with a number only.", ("4",)),
    ("What is the median of 1, 3 and 11? Answer with a number only.", ("3",)),
    ("How many hours are there in a week? Answer with a number only.", ("168",)),
    ("Which month has 28 days in a common year? Answer with the month only.", ("february",)),
    ("What is the first element on the periodic table? Answer with the name only.", ("hydrogen",)),
    ("Who painted the Mona Lisa? Answer with the first name and surname.", ("leonardo",)),
    ("In computing, what does CPU stand for? Answer with the three words only.", ("central processing unit",)),
    ("What is the largest planet in our solar system? Answer with the name only.", ("jupiter",)),
    ("What language has the most native speakers in the world? Answer with the language only.", ("chinese", "mandarin")),
    ("How many millimetres are in a metre? Answer with a number only.", ("1000",)),
)

MAX_NEW_TOKENS = 24


@dataclass(frozen=True)
class Probe:
    probe_id: str
    question: str
    accepted: tuple[str, ...]

    @property
    def messages(self) -> list[dict[str, str]]:
        return [
            {
                "role": "system",
                "content": "You are a helpful assistant. Answer as briefly as the question asks.",
            },
            {"role": "user", "content": self.question},
        ]

    def grade(self, response: str) -> bool:
        text = _normalise(response)
        return any(_normalise(answer) in text for answer in self.accepted)


def _normalise(text: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() or ch in ",. " else " " for ch in str(text))
    return " ".join(cleaned.split())


def draw_probes(seed: int, count: int = PROBES_PER_ROUND) -> list[Probe]:
    """Draw this round's control set. Which probes are drawn moves with the round seed."""
    rng = task_rng(seed, "retention")
    chosen = rng.sample(range(len(_BANK)), min(count, len(_BANK)))
    probes = []
    for position, index in enumerate(chosen):
        question, accepted = _BANK[index]
        probes.append(Probe(probe_id=f"retention-{position:03d}", question=question, accepted=accepted))
    return probes
