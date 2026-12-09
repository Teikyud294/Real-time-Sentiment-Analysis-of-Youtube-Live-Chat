
from __future__ import annotations

import unicodedata

from itertools import groupby, product
from math import prod
from collections.abc import Mapping, Iterable

import regex

from src.preprocessing.dictionary import (
    Dictionary,
    DOMAINS,
    normalize_domain,
    key,
)


class TextDeElongator:

    TOKEN = regex.compile(
        r"[\p{L}\p{M}\p{N}_]+"
        r"(?:[.\-&][\p{L}\p{M}\p{N}_]+)*"
    )

    TONE_MARKS = frozenset({
        "\u0300",
        "\u0301",
        "\u0303",
        "\u0309",
        "\u0323",
    })

    TELEX_PAIRS = frozenset({
        "aa", "ee", "oo", "dd"
    })

    MAX_TOKEN_LENGTH = 64
    MAX_CANDIDATES = 128

    def __init__(
        self,
        dictionary: Dictionary,
        entity_blocks: Mapping[
            str, Iterable[str]
        ] | None = None,
    ):

        self.dictionary = dictionary

        self.protected_vocab = (
            dictionary.protected_vocab
        )

        self.recovery_vocab = (
            dictionary.recovery_vocab_by_domain
        )

        self.domain_protected_vocab = (
            dictionary.domain_protected_vocab
        )

        entity_blocks = entity_blocks or {}

        self.blocked = {}
        self.aliases = {}

        for domain in DOMAINS:

            self.blocked[domain] = (
                dictionary.ambiguous_aliases[domain]
                | frozenset(
                    entity_blocks.get(domain, ())
                )
            )

            # Domain entity has higher priority
            # than general lexical mapping.
            self.aliases[domain] = {
                **dictionary.lexical_aliases["general"],
                **dictionary.lexical_aliases[domain],
                **dictionary.entity_aliases["general"],
                **dictionary.entity_aliases[domain],
            }

    @classmethod
    def _to_base(cls, char: str) -> str:

        decomposed = unicodedata.normalize(
            "NFD", char.lower()
        )

        result = "".join(
            value
            for value in decomposed
            if value not in cls.TONE_MARKS
        )

        return unicodedata.normalize(
            "NFC", result
        )

    def _group_options(
        self,
        group: str,
    ) -> tuple[str, ...]:

        if len(group) == 1:
            return (group,)

        # Preserve valid Telex pairs.
        if group.lower() in self.TELEX_PAIRS:
            return (group,)

        base = self._to_base(group[0])

        toned = [
            char
            for char in group
            if char.lower() != base
        ]

        # Reject groups containing conflicting tones.
        if len({
            char.lower()
            for char in toned
        }) > 1:

            return (group,)

        representative = (
            toned[0] if toned else group[0]
        )

        options = [group]

        # Keep up to three repeated characters
        # as recovery candidates.
        for count in range(
            1, min(3, len(group)) + 1
        ):

            options.append(
                representative * count
            )

        return tuple(
            dict.fromkeys(options)
        )

    def _is_protected(
        self,
        token: str,
        domain: str,
    ) -> bool:

        return (
            token in self.protected_vocab
            or token in self.domain_protected_vocab[domain]
            or token in self.blocked[domain]
        )

    def _canonical_key(
        self,
        token: str,
        domain: str,
    ) -> str | None:

        if token in self.blocked[domain]:
            return None

        aliases = self.aliases[domain]

        if token in aliases:

            canonical = aliases[token]

            if canonical is None:
                return None

            return key(canonical)

        return token

    def _select_candidate(
        self,
        candidates: set[str],
        groups: list[str],
        domain: str,
    ) -> str | None:

        if not candidates:
            return None

        # Repeated single-character expressions:
        # prioritize known multi-character aliases.
        if len(groups) == 1:

            repeated_aliases = {
                candidate
                for candidate in candidates
                if len(candidate) >= 2
                and candidate in self.aliases[domain]
                and self.aliases[domain][candidate]
                is not None
            }

            if repeated_aliases:
                candidates = repeated_aliases

        if len(candidates) == 1:
            return next(iter(candidates))

        # Group candidates by semantic canonical.
        canonical_groups = {}

        for candidate in candidates:

            canonical = self._canonical_key(
                candidate,
                domain
            )

            if canonical is None:
                continue

            canonical_groups.setdefault(
                canonical, set()
            ).add(candidate)

        # Multiple different meanings:
        # do not guess.
        if len(canonical_groups) != 1:
            return None

        equivalent = next(
            iter(canonical_groups.values())
        )

        # Prefer the longest equivalent candidate,
        # which requires fewer character deletions.
        return min(
            equivalent,
            key=lambda value: (-len(value), value)
        )

    def _normalize_token(
        self,
        token: str,
        domain: str,
    ) -> str:

        lower = token.lower()

        # Protect numeric, mixed and compound tokens.
        if not token.isalpha():
            return token

        if not (
            2 <= len(lower) <= self.MAX_TOKEN_LENGTH
        ):
            return token

        # Protect valid words and existing aliases.
        if self._is_protected(lower, domain):
            return token

        groups = [
            "".join(group)
            for _, group in groupby(
                lower,
                key=self._to_base
            )
        ]

        # No repeated characters.
        if all(
            len(group) == 1
            for group in groups
        ):
            return token

        options = [
            self._group_options(group)
            for group in groups
        ]

        # Limit candidate combinations.
        total = prod(
            len(option)
            for option in options
        )

        if total > self.MAX_CANDIDATES:
            return token

        vocabulary = self.recovery_vocab[domain]

        candidates = set()

        for combination in product(*options):

            candidate = "".join(combination)

            if candidate == lower:
                continue

            if candidate in self.blocked[domain]:
                continue

            if candidate in vocabulary:
                candidates.add(candidate)

        selected = self._select_candidate(
            candidates,
            groups,
            domain
        )

        return (
            selected
            if selected is not None
            else token
        )

    def normalize(
        self,
        text: str,
        domain: str = "general",
    ) -> str:

        domain = normalize_domain(domain)

        return self.TOKEN.sub(
            lambda match: self._normalize_token(
                match.group(),
                domain
            ),
            text
        )
