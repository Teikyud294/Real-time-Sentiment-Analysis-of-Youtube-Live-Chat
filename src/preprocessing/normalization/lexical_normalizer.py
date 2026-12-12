
from __future__ import annotations

import unicodedata

from collections.abc import Mapping, Iterable

import regex

from src.preprocessing.dictionary import (
    Dictionary,
    DOMAINS,
    normalize_domain,
    key,
)

from src.preprocessing.normalization.spans_protector import mask_spans


class LexicalNormalizer:

    TOKEN = (
        r"[\p{L}\p{M}\p{N}_]+"
        r"(?:[.\-&][\p{L}\p{M}\p{N}_]+)*"
    )

    VOWELS = frozenset(
        "aăâeêioôơuưy"
    )

    MAX_TOKEN_LENGTH = 32

    TELEX = {
        "uwow": "ươ",
        "uow": "ươ",
        "dd": "đ",
        "aa": "â",
        "aw": "ă",
        "ee": "ê",
        "oo": "ô",
        "ow": "ơ",
        "uw": "ư",
    }

    TELEX_TONES = {
        "s": "\u0301",
        "f": "\u0300",
        "r": "\u0309",
        "x": "\u0303",
        "j": "\u0323",
    }

    VNI = {
        "u7o7": "ươ",
        "d9": "đ",
        "a6": "â",
        "e6": "ê",
        "o6": "ô",
        "a8": "ă",
        "o7": "ơ",
        "u7": "ư",
    }

    VNI_TONES = {
        "1": "\u0301",
        "2": "\u0300",
        "3": "\u0309",
        "4": "\u0303",
        "5": "\u0323",
    }

    def __init__(
        self,
        dictionary: Dictionary,
        entity_blocks: Mapping[
            str, Iterable[str]
        ] | None = None,
    ):

        self.standard = (
            dictionary.vietnamese_vocab
        )

        self.protected_vocab = (
            dictionary.protected_vocab
        )

        self.domain_protected_vocab = (
            dictionary.domain_protected_vocab
        )

        self.telex_pattern = self._build_decoder(
            self.TELEX
        )

        self.vni_pattern = self._build_decoder(
            self.VNI
        )

        entity_blocks = entity_blocks or {}

        self.aliases = {}
        self.patterns = {}
        self.blocked = {}

        for domain in DOMAINS:

            blocked = (
                dictionary.ambiguous_aliases[domain]
                | frozenset(
                    entity_blocks.get(domain, ())
                )
            )

            self.blocked[domain] = blocked

            aliases = {
                **dictionary.lexical_aliases["general"],
                **dictionary.lexical_aliases[domain],
            }

            # Preserve known ambiguous aliases.
            for surface in blocked:

                aliases[surface] = None

            self.aliases[domain] = aliases

            self.patterns[domain] = (
                self._build_pattern(aliases)
            )


        self.multiword_blocks = {
            domain: frozenset(
                surface
                for surface, canonical
                in aliases.items()
                if canonical is None
                and len(surface.split()) > 1
            )
            for domain, aliases in self.aliases.items()
        }
        

    @staticmethod
    def _build_decoder(
        rules: Mapping[str, str],
    ) -> regex.Pattern:

        alternatives = "|".join(
            regex.escape(surface)
            for surface in sorted(
                rules,
                key=lambda value: (
                    -len(value),
                    value
                )
            )
        )

        return regex.compile(alternatives)

    @classmethod
    def _build_pattern(
        cls,
        aliases: Mapping[str, str | None],
    ) -> regex.Pattern:

        surfaces = sorted(
            (
                surface
                for surface in aliases
                if surface
            ),
            key=lambda value: (
                -len(value),
                value
            )
        )

        token_pattern = (
            r"(?P<token>" + cls.TOKEN + r")"
        )

        if not surfaces:

            return regex.compile(
                token_pattern
            )

        alternatives = "|".join(
            regex.escape(surface)
            for surface in surfaces
        )

        alias_pattern = (
            r"(?<!\w)"
            r"(?<!\w[.\-&])"
            r"(?P<alias>"
            + alternatives
            + r")"
            r"(?!\w)"
            r"(?![.\-&]\w)"
        )

        return regex.compile(
            alias_pattern
            + "|"
            + token_pattern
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

    def _tone_candidates(
        self,
        base: str,
        tone: str,
        domain: str,
    ) -> set[str]:

        candidates = set()

        if not base.isalpha():
            return candidates

        for i, char in enumerate(base):

            if char not in self.VOWELS:
                continue

            candidate = (
                base[:i]
                + char
                + tone
                + base[i + 1:]
            )

            candidate = unicodedata.normalize(
                "NFC", candidate
            )

            if (
                candidate in self.standard
                and candidate not in self.blocked[domain]
            ):

                candidates.add(candidate)

        return candidates

    def _recover_candidates(
        self,
        token: str,
        decoder: regex.Pattern,
        rules: Mapping[str, str],
        tones: Mapping[str, str],
        internal_after: str,
        domain: str,
    ) -> set[str]:

        candidates = set()

        def decode(value: str) -> str:

            return decoder.sub(
                lambda match: rules[match.group()],
                value
            )

        # 1. Decode without tone key.
        base = decode(token)

        if (
            base != token
            and base.isalpha()
            and base in self.standard
            and base not in self.blocked[domain]
        ):

            candidates.add(base)

        # 2. Decode internal and final tone keys.
        for i, char in enumerate(token):

            if char not in tones:
                continue

            if i == 0:
                continue

            # Internal tone keys must follow
            # a vowel or a vowel-modifying key.
            if (
                i != len(token) - 1
                and token[i - 1] not in internal_after
            ):
                continue

            raw_base = (
                token[:i]
                + token[i + 1:]
            )

            base = decode(raw_base)

            candidates.update(
                self._tone_candidates(
                    base,
                    tones[char],
                    domain
                )
            )

        return candidates

    def _correct_telex(
        self,
        token: str,
        domain: str,
    ) -> str:

        candidates = self._recover_candidates(
            token=token,
            decoder=self.telex_pattern,
            rules=self.TELEX,
            tones=self.TELEX_TONES,
            internal_after="aeiouyw",
            domain=domain,
        )

        if len(candidates) == 1:

            return next(iter(candidates))

        return token

    def _correct_vni(
        self,
        token: str,
        domain: str,
    ) -> str:

        # Only accept one VNI tone digit.
        tone_count = sum(
            char in self.VNI_TONES
            for char in token
        )

        if tone_count != 1:
            return token

        candidates = self._recover_candidates(
            token=token,
            decoder=self.vni_pattern,
            rules=self.VNI,
            tones=self.VNI_TONES,
            internal_after="aeiouy678",
            domain=domain,
        )

        if len(candidates) == 1:

            return next(iter(candidates))

        return token

    def _recover_word(
        self,
        token: str,
        domain: str,
    ) -> str:

        lower = token.lower()

        # Protect recognized words and aliases.
        if self._is_protected(lower, domain):
            return token

        # Protect short or excessively long tokens.
        if not (
            3 <= len(lower) <= self.MAX_TOKEN_LENGTH
        ):
            return token

        # This recovery version handles
        # ASCII Telex/VNI input only.
        if not lower.isascii():
            return token

        # Telex recovery
        if lower.isalpha():

            return self._correct_telex(
                lower,
                domain
            )

        # VNI recovery
        if regex.fullmatch(
            r"[a-z][a-z0-9]*",
            lower
        ):

            if any(
                char.isdigit()
                for char in lower
            ):

                return self._correct_vni(
                    lower,
                    domain
                )

        return token


    def protect_ambiguous(
        self,
        text: str,
        domain: str,
        mapping: dict[str, str],
    ) -> str:

        domain = normalize_domain(domain)

        blocked = self.multiword_blocks[domain]

        if not blocked:
            return text

        def replace(match):

            surface = match.group()

            if (
                match.groupdict().get("alias") is not None
                and key(surface) in blocked
            ):
                return mask_value(surface, mapping)

            return surface

        return self.patterns[domain].sub(
            replace,
            text
        )


    def normalize(
        self,
        text: str,
        domain: str = "general",
    ) -> str:

        domain = normalize_domain(domain)

        aliases = self.aliases[domain]

        def replace(
            match: regex.Match
        ) -> str:

            surface = match.group()

            groups = match.groupdict()

            # 1. Lexical replacement
            if groups.get("alias") is not None:

                canonical = aliases.get(
                    key(surface)
                )

                if canonical is None:
                    return surface

                return canonical

            # 2. Telex / VNI recovery
            return self._recover_word(
                surface,
                domain
            )

        return self.patterns[domain].sub(
            replace,
            text
        )
