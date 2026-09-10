from __future__ import annotations

from dataclasses import dataclass, field

from .phonology import final_phoneme_class, harmony_class, is_rounded

Context = "callable"


@dataclass(frozen=True)
class Allomorph:
    surface: str
    harmony: str | None = None
    after: tuple[str, ...] = ()
    rounded: bool | None = None

    def licensed(self, stem: str) -> bool:
        if self.harmony is not None and harmony_class(stem) != self.harmony:
            return False
        if self.after and final_phoneme_class(stem) not in self.after:
            return False
        if self.rounded is not None and is_rounded(stem) != self.rounded:
            return False
        return True


@dataclass(frozen=True)
class Paradigm:
    slot: str
    tag: str
    allomorphs: tuple[Allomorph, ...]
    optional: bool = True

    def match_at_end(self, word: str) -> list[tuple[str, str, bool]]:
        out: list[tuple[str, str, bool]] = []
        for allo in sorted(self.allomorphs, key=lambda a: len(a.surface), reverse=True):
            s = allo.surface
            if len(word) - len(s) >= 1 and word.endswith(s):
                stem = word[: -len(s)]
                out.append((stem, s, allo.licensed(stem)))
        return out


def _harmony_pair(front: str, back: str, **kw) -> tuple[Allomorph, ...]:
    return (
        Allomorph(front, harmony="front", **kw),
        Allomorph(back, harmony="back", **kw),
    )


PLURAL = Paradigm(
    "PLURAL", "PL",
    (
        *_harmony_pair("лер", "лар", after=("vowel", "sonorant")),
        *_harmony_pair("дер", "дар", after=("voiced",)),
        *_harmony_pair("тер", "тар", after=("voiceless",)),
    ),
)

POSSESSIVE = Paradigm(
    "POSSESSIVE", "POSS",
    (
        Allomorph("ым", harmony="back", after=("voiced", "voiceless", "sonorant")),
        Allomorph("ім", harmony="front", after=("voiced", "voiceless", "sonorant")),
        Allomorph("м", after=("vowel",)),
        Allomorph("ың", harmony="back", after=("voiced", "voiceless", "sonorant")),
        Allomorph("ің", harmony="front", after=("voiced", "voiceless", "sonorant")),
        Allomorph("ң", after=("vowel",)),
        Allomorph("сы", harmony="back", after=("vowel",)),
        Allomorph("сі", harmony="front", after=("vowel",)),
        Allomorph("ы", harmony="back", after=("voiced", "voiceless", "sonorant")),
        Allomorph("і", harmony="front", after=("voiced", "voiceless", "sonorant")),
        Allomorph("мыз", harmony="back"),
        Allomorph("міз", harmony="front"),
        Allomorph("ңыз", harmony="back"),
        Allomorph("ңіз", harmony="front"),
    ),
)

CASE = Paradigm(
    "CASE", "CASE",
    (
        *_harmony_pair("нің", "ның", after=("vowel", "sonorant")),
        *_harmony_pair("дің", "дың", after=("voiced",)),
        *_harmony_pair("тің", "тың", after=("voiceless",)),
        Allomorph("ге", harmony="front", after=("vowel", "voiced", "sonorant")),
        Allomorph("ға", harmony="back", after=("vowel", "voiced", "sonorant")),
        Allomorph("ке", harmony="front", after=("voiceless",)),
        Allomorph("қа", harmony="back", after=("voiceless",)),
        Allomorph("на", harmony="back", after=("vowel",)),
        Allomorph("не", harmony="front", after=("vowel",)),
        *_harmony_pair("ні", "ны", after=("vowel", "sonorant")),
        *_harmony_pair("ді", "ды", after=("voiced",)),
        *_harmony_pair("ті", "ты", after=("voiceless",)),
        *_harmony_pair("де", "да", after=("vowel", "voiced", "sonorant")),
        *_harmony_pair("те", "та", after=("voiceless",)),
        *_harmony_pair("нен", "нан", after=("sonorant",)),
        *_harmony_pair("ден", "дан", after=("vowel", "voiced")),
        *_harmony_pair("тен", "тан", after=("voiceless",)),
        Allomorph("мен", after=("vowel", "sonorant")),
        Allomorph("бен", after=("voiced",)),
        Allomorph("пен", after=("voiceless",)),
    ),
)


NEGATION = Paradigm(
    "NEGATION", "NEG",
    (
        *_harmony_pair("ме", "ма", after=("vowel", "voiced", "sonorant")),
        *_harmony_pair("бе", "ба", after=("voiced",)),
        *_harmony_pair("пе", "па", after=("voiceless",)),
    ),
)

TENSE = Paradigm(
    "TENSE", "TAM",
    (
        *_harmony_pair("ді", "ды", after=("vowel", "voiced", "sonorant")),
        *_harmony_pair("ті", "ты", after=("voiceless",)),
        Allomorph("ген", harmony="front", after=("vowel", "voiced", "sonorant")),
        Allomorph("ған", harmony="back", after=("vowel", "voiced", "sonorant")),
        Allomorph("кен", harmony="front", after=("voiceless",)),
        Allomorph("қан", harmony="back", after=("voiceless",)),
        Allomorph("й", after=("vowel",)),
        Allomorph("е", harmony="front", after=("voiced", "voiceless", "sonorant")),
        Allomorph("а", harmony="back", after=("voiced", "voiceless", "sonorant")),
    ),
)

PERSON = Paradigm(
    "PERSON", "PERS",
    (
        Allomorph("мын", harmony="back"),
        Allomorph("мін", harmony="front"),
        Allomorph("сың", harmony="back"),
        Allomorph("сің", harmony="front"),
        Allomorph("сыз", harmony="back"),
        Allomorph("сіз", harmony="front"),
        Allomorph("мыз", harmony="back"),
        Allomorph("міз", harmony="front"),
        Allomorph("м", after=("vowel",)),
        Allomorph("ң", after=("vowel",)),
        Allomorph("қ", harmony="back", after=("vowel",)),
        Allomorph("к", harmony="front", after=("vowel",)),
    ),
)

ORDER: tuple[Paradigm, ...] = (
    PLURAL, POSSESSIVE, CASE,
    NEGATION, TENSE, PERSON,
)

NOMINAL_CHAIN = (PLURAL, POSSESSIVE, CASE)
VERBAL_CHAIN = (NEGATION, TENSE, PERSON)
