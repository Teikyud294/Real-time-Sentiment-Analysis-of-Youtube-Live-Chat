
from __future__ import annotations

from functools import lru_cache
from collections.abc import Mapping, Iterable

import regex

from src.preprocessing.dictionary import (
    Dictionary,
    DOMAINS,
    normalize_domain,
    key,
)


class StickyTextSeparator:

    TOKEN = regex.compile(
        r"[\p{L}\p{M}\p{N}_]+"
        r"(?:[.\-&][\p{L}\p{M}\p{N}_]+)*"
    )

    MIN_TOKEN_LENGTH = 4
    MAX_TOKEN_LENGTH = 64

    SHORT_PENALTY = 1.5
    ASCII_PENALTY = 0.5

    MIN_SCORE_MARGIN = 0.5

    CACHE_SIZE = 8192

    def __init__(
        self,
        dictionary: Dictionary,
        entity_blocks: Mapping[
            str, Iterable[str]
        ] | None = None,
    ):

        self.protected_vocab = (
            dictionary.sticky_protected_vocab
        )

        self.domain_protected_vocab = (
            dictionary.domain_protected_vocab
        )

        self.split_vocab = dictionary.split_vocab

        entity_blocks = entity_blocks or {}

        self.blocked = {}
        self.vocabularies = {}
        self.max_word_length = {}

        for domain in DOMAINS:

            blocked = (
                dictionary.ambiguous_aliases[domain]
                | frozenset(
                    entity_blocks.get(domain, ())
                )
            )

            self.blocked[domain] = blocked

            # Exclude ambiguous entries from DP.
            vocabulary = (
                self.split_vocab
                | dictionary.domain_vocab[domain]
            ) - blocked

            self.vocabularies[domain] = vocabulary

            self.max_word_length[domain] = max(
                map(len, vocabulary),
                default=0
            )

        self.trusted_phrases = (
            self._build_trusted_phrases(
                dictionary.trusted_phrases
            )
        )

        # Each instance owns its cache.
        self._cached_split = lru_cache(
            maxsize=self.CACHE_SIZE
        )(self._split_token_impl)

    @staticmethod
    def _build_trusted_phrases(
        phrases: Iterable[str],
    ) -> dict[str, str]:

        candidates = {}

        for phrase in phrases:

            parts = key(phrase).split()

            if len(parts) < 2:
                continue

            if not all(
                part.isalpha()
                for part in parts
            ):
                continue

            surface = "".join(parts)

            separated = " ".join(parts)

            candidates.setdefault(
                surface, set()
            ).add(separated)

        return {
            surface: next(iter(values))
            for surface, values
            in candidates.items()
            if len(values) == 1
        }

    def _word_cost(
        self,
        word: str,
    ) -> float:

        cost = 1.0

        if len(word) <= 2:
            cost += self.SHORT_PENALTY

        if word.isascii():
            cost += self.ASCII_PENALTY

        return cost

    def _segment(
        self,
        token: str,
        domain: str,
    ) -> list[tuple[float, tuple[str, ...]]]:

        vocabulary = self.vocabularies[domain]

        max_length = self.max_word_length[domain]

        n = len(token)

        dp = [
            [] for _ in range(n + 1)
        ]

        # Base case
        dp[n] = [(0.0, ())]

        # Bottom-up Dynamic Programming
        for i in range(n - 1, -1, -1):

            candidates = []

            end = min(
                n,
                i + max_length
            )

            for j in range(i + 1, end + 1):

                word = token[i:j]

                if word not in vocabulary:
                    continue

                if not dp[j]:
                    continue

                word_cost = self._word_cost(word)

                for next_cost, next_parts in dp[j]:

                    candidates.append((
                        word_cost + next_cost,
                        (word,) + next_parts
                    ))

            # Keep only two best candidates.
            dp[i] = sorted(
                set(candidates),
                key=lambda item: (
                    item[0],
                    item[1]
                )
            )[:2]

        return dp[0]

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

    def _split_token_impl(
        self,
        token: str,
        domain: str,
    ) -> str:

        lower = token.lower()

        # Protect numeric, mixed and compound tokens.
        if not lower.isalpha():
            return token

        # Early return for valid words and aliases.
        if self._is_protected(lower, domain):
            return token

        # Limit DP workload.
        if not (
            self.MIN_TOKEN_LENGTH
            <= len(lower)
            <= self.MAX_TOKEN_LENGTH
        ):
            return token

        # High-confidence phrases from dictionary.
        trusted = self.trusted_phrases.get(lower)

        if trusted is not None:

            blocked = self.blocked[domain]

            if (
                trusted not in blocked
                and all(
                    part not in blocked
                    for part in trusted.split()
                )
            ):
                return trusted

            return token

        # Unknown ASCII tokens are too ambiguous
        # for automatic segmentation.
        if lower.isascii():
            return token

        # Dynamic Programming
        candidates = self._segment(
            lower,
            domain
        )

        if not candidates:
            return token

        best_cost, best_parts = candidates[0]

        if len(best_parts) < 2:
            return token

        # Reject excessive ASCII fragmentation.
        if all(
            part.isascii() and len(part) <= 2
            for part in best_parts
        ):
            return token

        # Check ambiguity between top candidates.
        if len(candidates) > 1:

            second_cost = candidates[1][0]

            margin = second_cost - best_cost

            if margin < self.MIN_SCORE_MARGIN:
                return token

        separated = " ".join(best_parts)

        if separated in self.blocked[domain]:
            return token

        return separated

    def separate(
        self,
        text: str,
        domain: str = "general",
    ) -> str:

        domain = normalize_domain(domain)

        return self.TOKEN.sub(
            lambda match: self._cached_split(
                match.group(),
                domain
            ),
            text
        )

    def cache_info(self):

        return self._cached_split.cache_info()

    def clear_cache(self):

        self._cached_split.cache_clear()
