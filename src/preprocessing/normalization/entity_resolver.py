
from __future__ import annotations

import unicodedata

from collections import defaultdict
from collections.abc import Mapping

import regex

from src.preprocessing.dictionary import (
    DOMAINS,
    normalize_domain,
    key,
)

from src.preprocessing.normalization.spans_protector import (
    mask_value,
)


class EntityResolver:

    DOMAINS = DOMAINS

    def __init__(
        self,
        domain_aliases: Mapping[
            str,
            Mapping[str, str | None]
        ],
    ):

        self.aliases = {}
        self.patterns = {}
        self.blocked_aliases = {}

        general = dict(
            domain_aliases.get("general", {})
        )

        for domain in self.DOMAINS:

            effective = {
                **general,
                **domain_aliases.get(domain, {}),
            }

            aliases = self._prepare_aliases(
                effective
            )

            self.aliases[domain] = aliases

            self.patterns[domain] = (
                self._build_pattern(aliases)
            )

            self.blocked_aliases[domain] = frozenset(
                surface
                for surface, canonical in aliases.items()
                if canonical is None
            )

    @staticmethod
    def _prepare_aliases(
        entries: Mapping[str, str | None],
    ) -> dict[str, str | None]:

        candidates = defaultdict(set)

        for surface, canonical in entries.items():

            surface = key(surface)

            if not surface:
                continue

            if canonical is None:

                candidates[surface].add(None)
                continue

            canonical = unicodedata.normalize(
                "NFC", canonical.strip()
            )

            if not canonical:

                candidates[surface].add(None)
                continue

            candidates[surface].add(canonical)

        canonicals = {
            canonical
            for values in candidates.values()
            for canonical in values
            if canonical is not None
        }

        for canonical in canonicals:

            candidates[key(canonical)].add(
                canonical
            )

        aliases = {}

        for surface, values in candidates.items():

            if None in values or len(values) != 1:

                aliases[surface] = None

            else:

                aliases[surface] = next(
                    iter(values)
                )

        return aliases

    @staticmethod
    def _build_pattern(
        aliases: Mapping[str, str | None],
    ) -> regex.Pattern | None:

        if not aliases:
            return None

        surfaces = sorted(
            aliases,
            key=lambda value: (-len(value), value)
        )

        alternatives = "|".join(
            regex.escape(surface)
            for surface in surfaces
        )

        return regex.compile(
            r"(?<!\w)"
            r"(?<!\w[.\-&])"
            r"(?:" + alternatives + r")"
            r"(?!\w)"
            r"(?![.\-&]\w)",
            regex.IGNORECASE
        )

    def resolve(
        self,
        text: str,
        domain: str,
        mapping: dict[str, str],
    ) -> str:

        domain = normalize_domain(domain)

        pattern = self.patterns[domain]

        if pattern is None:
            return text

        aliases = self.aliases[domain]

        def replace(match: regex.Match) -> str:

            surface = match.group()

            lookup = key(surface)

            if lookup not in aliases:
                return surface

            canonical = aliases[lookup]

            if canonical is None:

                return mask_value(
                    surface,
                    mapping
                )

            return mask_value(
                canonical,
                mapping
            )

        return pattern.sub(
            replace,
            text
        )
