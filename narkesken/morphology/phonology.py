from __future__ import annotations

FRONT_VOWELS = set("әеіөүэ")
BACK_VOWELS = set("аоұыя")
NEUTRAL_VOWELS = set("иуё")
VOWELS = FRONT_VOWELS | BACK_VOWELS | NEUTRAL_VOWELS

ROUNDED_VOWELS = set("оөұүёю")
HIGH_VOWELS = set("ыіұүи")

VOICELESS = set("пфктсшщхһцч")
VOICED = set("бвгғджзһ")
SONORANTS = set("рлмнңйуview".replace("view", ""))
SONORANTS = set("рлмнңй")


def last_vowel(word: str) -> str | None:
    for ch in reversed(word):
        if ch in VOWELS:
            return ch
    return None


def harmony_class(word: str) -> str:
    v = None
    for ch in reversed(word):
        if ch in FRONT_VOWELS:
            return "front"
        if ch in BACK_VOWELS:
            return "back"
        if ch in NEUTRAL_VOWELS and v is None:
            v = ch
    if v in {"и", "ё"}:
        return "front"
    return "back"


def is_rounded(word: str) -> bool:
    v = last_vowel(word)
    return v in ROUNDED_VOWELS


def final_phoneme_class(word: str) -> str:
    if not word:
        return "vowel"
    last = word[-1]
    if last in VOWELS:
        return "vowel"
    if last in VOICELESS:
        return "voiceless"
    if last in SONORANTS:
        return "sonorant"
    if last in VOICED:
        return "voiced"
    return "voiced"
