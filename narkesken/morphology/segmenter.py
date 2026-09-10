from __future__ import annotations

from dataclasses import dataclass, field

from . import suffixes as S
from .phonology import VOWELS


@dataclass
class Morpheme:
    surface: str
    tag: str
    licensed: bool


@dataclass
class Analysis:
    root: str
    morphemes: list[Morpheme] = field(default_factory=list)
    chain: str = "nominal"
    score: float = 0.0

    @property
    def suffix_chain(self) -> list[str]:
        return [m.surface for m in self.morphemes]

    @property
    def tags(self) -> list[str]:
        return [m.tag for m in self.morphemes]

    def gloss(self) -> str:
        return "+".join([self.root, *self.tags]) if self.morphemes else self.root


class KazakhSegmenter:
    def __init__(
        self,
        *,
        min_root_len: int = 2,
        lambda_seg: float = 0.35,
        lambda_len: float = 0.08,
        unlicensed_penalty: float = 0.9,
        licensed_bonus: float = 1.0,
        beam_size: int = 8,
    ) -> None:
        self.min_root_len = min_root_len
        self.lambda_seg = lambda_seg
        self.lambda_len = lambda_len
        self.unlicensed_penalty = unlicensed_penalty
        self.licensed_bonus = licensed_bonus
        self.beam_size = beam_size

    def analyze(self, word: str, *, top_k: int = 1) -> list[Analysis]:
        word = word.strip().lower()
        candidates: list[Analysis] = []
        for chain_name, chain in (("nominal", S.NOMINAL_CHAIN), ("verbal", S.VERBAL_CHAIN)):
            candidates.extend(self._search_chain(word, chain, chain_name))
        candidates.append(Analysis(root=word, morphemes=[], chain="root",
                                   score=self._root_only_score(word)))
        candidates.sort(key=lambda a: a.score, reverse=True)
        seen: set[tuple] = set()
        unique: list[Analysis] = []
        for a in candidates:
            key = (a.root, tuple(a.tags))
            if key not in seen:
                seen.add(key)
                unique.append(a)
        return unique[:top_k]

    def best(self, word: str) -> Analysis:
        return self.analyze(word, top_k=1)[0]

    def root_of(self, word: str) -> str:
        return self.best(word).root

    def _root_only_score(self, word: str) -> float:
        has_vowel = any(c in VOWELS for c in word)
        return (0.15 if has_vowel else -0.2) - self.lambda_len * self._root_deficit(word)

    def _root_deficit(self, root: str) -> float:
        deficit = max(0, self.min_root_len + 1 - len(root))
        if not any(c in VOWELS for c in root):
            deficit += 2
        return float(deficit)

    def _search_chain(self, word: str, chain, chain_name: str) -> list[Analysis]:
        beam: list[tuple[str, list[Morpheme], float]] = [(word, [], 0.0)]
        completed: list[Analysis] = []

        for paradigm in reversed(chain):
            next_beam: list[tuple[str, list[Morpheme], float]] = []
            for stem, morphs, score in beam:
                next_beam.append((stem, morphs, score))
                for new_stem, surf, licensed in paradigm.match_at_end(stem):
                    if len(new_stem) < self.min_root_len:
                        continue
                    delta = (self.licensed_bonus if licensed
                             else -self.unlicensed_penalty)
                    delta -= self.lambda_seg
                    m = Morpheme(surface=surf, tag=paradigm.tag, licensed=licensed)
                    next_beam.append((new_stem, [m, *morphs], score + delta))
            next_beam.sort(key=lambda t: t[2], reverse=True)
            beam = next_beam[: self.beam_size]

        for stem, morphs, score in beam:
            if not morphs:
                continue
            final = score - self.lambda_len * self._root_deficit(stem)
            completed.append(Analysis(root=stem, morphemes=morphs,
                                      chain=chain_name, score=final))
        return completed


_DEFAULT = KazakhSegmenter()


def segment(word: str) -> Analysis:
    return _DEFAULT.best(word)


def root_suffix(word: str) -> tuple[str, list[str]]:
    a = _DEFAULT.best(word)
    return a.root, a.suffix_chain
