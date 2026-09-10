from __future__ import annotations

import re
import sys
import unicodedata

KAZAKH_LOWER = "аәбвгғдеёжзийкқлмнңоөпрстуұүфхһцчшщъыіьэюя"
ALLOWED_CHARS = set(KAZAKH_LOWER) | {" "}

LATIN_TO_CYRILLIC = {
    "a": "а", "e": "е", "o": "о", "c": "с", "p": "р",
    "x": "х", "y": "у", "k": "к", "m": "м", "t": "т",
    "h": "һ", "b": "в",
}

DIGIT_WORDS = {
    "0": "нөл", "1": "бір", "2": "екі", "3": "үш", "4": "төрт",
    "5": "бес", "6": "алты", "7": "жеті", "8": "сегіз", "9": "тоғыз",
}

ABBREVIATIONS = {
    "т.б.": "тағы басқа",
    "т.с.с.": "тағы сол сияқты",
    "және т.б.": "және тағы басқа",
    "ғ.": "ғасыр",
    "жыл.": "жыл",
}

_WHITESPACE_RE = re.compile(r"\s+")
_LATIN_RUN_RE = re.compile(r"[a-z]+")


def _fix_homoglyphs(text: str) -> str:
    def repl(m: re.Match) -> str:
        run = m.group(0)
        if all(ch in LATIN_TO_CYRILLIC for ch in run):
            return "".join(LATIN_TO_CYRILLIC[ch] for ch in run)
        return run

    return _LATIN_RUN_RE.sub(repl, text)


def _expand_digits(text: str) -> str:
    return re.sub(
        r"\d+",
        lambda m: " ".join(DIGIT_WORDS[d] for d in m.group(0)),
        text,
    )


def normalize_text(text: str | None, *, expand_digits: bool = True,
                   keep_unknown: bool = False) -> str:
    if not text:
        return ""

    text = unicodedata.normalize("NFC", text).lower()

    for abbr, full in ABBREVIATIONS.items():
        text = text.replace(abbr, f" {full} ")

    text = _fix_homoglyphs(text)

    if expand_digits:
        text = _expand_digits(text)

    cleaned = []
    for ch in text:
        if ch in ALLOWED_CHARS:
            cleaned.append(ch)
        elif keep_unknown:
            cleaned.append(ch)
        else:
            cleaned.append(" ")
    text = "".join(cleaned)

    return _WHITESPACE_RE.sub(" ", text).strip()


if __name__ == "__main__":
    sample = " ".join(sys.argv[1:]) or "Сәлеметсіз бе, әлем! 12 saǵat, т.б."
    print(f"raw:        {sample!r}")
    print(f"normalized: {normalize_text(sample)!r}")
