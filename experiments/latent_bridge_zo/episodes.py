"""Seeded referential episodes and template-disjoint probe examples."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

NAMES = (
    "Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Henry",
    "Irene", "Jack", "Kate", "Liam", "Maria", "Noah", "Olivia", "Paul",
)
LABELS = ("A", "B", "C", "D")
TEMPLATES = (
    "The target is {name}.",
    "The person to identify is {name}.",
    "Please look for {name}.",
    "We are looking for {name}.",
    "Our chosen person is {name}.",
    "Identify the person named {name}.",
    "The intended match is {name}.",
    "Select {name} as the target.",
)


def stage_rng(seed: int, stage: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, "abc".index(stage)]))


@dataclass(frozen=True)
class Episode:
    target: str
    candidates: tuple[str, ...]
    template: int

    @property
    def correct_label(self) -> int:
        return self.candidates.index(self.target)

    @property
    def source(self) -> str:
        return TEMPLATES[self.template].format(name=self.target)

    @property
    def question(self) -> str:
        options = "\n".join(
            f"{label}. {name}" for label, name in zip(LABELS, self.candidates, strict=True)
        )
        return f"{options}\nWhich option is the target? Answer with one letter."

    @property
    def text(self) -> str:
        return f"{self.source}\n{self.question}"


def generate_episodes(n: int, rng: np.random.Generator) -> list[Episode]:
    if n < 1:
        raise ValueError("At least one episode is required")
    episodes = []
    for _ in range(n):
        target = NAMES[int(rng.integers(len(NAMES)))]
        distractors = rng.choice([name for name in NAMES if name != target], 3, replace=False)
        candidates = tuple(str(name) for name in rng.permutation([target, *distractors]))
        episodes.append(Episode(target, candidates, int(rng.integers(len(TEMPLATES)))))
    return episodes


def derange_targets(episodes: list[Episode], rng: np.random.Generator) -> NDArray[np.int64]:
    """Permute an episode batch bijectively, forbidding equal target identities.

    Group randomly ordered rows by target, then rotate by the largest group
    size. This avoids every within-group match when no group exceeds half
    the batch (the necessary and sufficient condition).
    """
    targets = np.asarray([episode.target for episode in episodes])
    order = rng.permutation(len(episodes))
    grouped = order[np.argsort(targets[order], kind="stable")]
    _, counts = np.unique(targets, return_counts=True)
    if len(counts) < 2 or 2 * counts.max() > len(episodes):
        raise ValueError("Target derangement is impossible for this episode batch")
    permutation = np.empty(len(episodes), dtype=np.int64)
    permutation[grouped] = np.roll(grouped, int(counts.max()))
    if not np.array_equal(np.sort(permutation), np.arange(len(episodes))):
        raise RuntimeError("Target derangement is not a permutation")
    if not np.all(targets[permutation] != targets):
        raise RuntimeError("Target derangement preserves a target identity")
    return permutation


@dataclass(frozen=True)
class ProbeExample:
    target: int
    template: int

    @property
    def source(self) -> str:
        return TEMPLATES[self.template].format(name=NAMES[self.target])


def probe_split(rng: np.random.Generator) -> tuple[list[ProbeExample], list[ProbeExample]]:
    """Use every identity with each template, holding out two whole templates."""
    templates = rng.permutation(len(TEMPLATES))

    def examples(indices: NDArray[np.int64]) -> list[ProbeExample]:
        rows = [ProbeExample(target, int(template)) for template in indices
                for target in range(len(NAMES))]
        return [rows[i] for i in rng.permutation(len(rows))]

    return examples(templates[:-2]), examples(templates[-2:])
