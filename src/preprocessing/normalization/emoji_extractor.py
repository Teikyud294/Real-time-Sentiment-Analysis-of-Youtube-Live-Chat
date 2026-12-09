from __future__ import annotations
from collections.abc import Mapping
import regex

from src.preprocessing.normalization.spans_protector import mask_value


class EmojiExtractor:

    MAX_REPEAT = 2
    CUSTOM_EMOJI = (r":[a-zA-Z0-9_-]{2,}:")
    UNICODE_EMOJI = (
        r"(?="
        r"\p{Extended_Pictographic}"
        r"|\p{Regional_Indicator}"
        r"|\p{Emoji_Modifier}"
        r"|[0-9#*]\uFE0F?\u20E3"
        r")\X"
    )

    REPEATED_SMILE = (
        r"[:;=]-?"
        r"(?:"
        r"(?P<punct>[()<>])(?P=punct){2,}"
        r"|"
        r"(?P<letter>[DdVvPp])(?P=letter){2,}(?!\w)"
        r")"
    )

    REPEATED_BRACKET = (r"(?P<bracket>[()])(?P=bracket){2,}")



    def __init__(self, emoji_aliases: Mapping[str, str], custom_aliases: Mapping[str, str]):
        self.emoji_aliases = dict(emoji_aliases)
        self.custom_aliases = {
            surface.lower(): canonical 
            for surface, canonical in custom_aliases.items()
        }

        self.canonicals = frozenset(self.emoji_aliases.values()) | frozenset(self.custom_aliases.values())
        self.pattern = self._build_pattern()



    @staticmethod
    def _build_alias_pattern(alias: str) -> str:
        pattern = regex.escape(alias)

        if alias[0].isalnum() or alias[0] == "_":
            pattern = r"(?<!\w)" + pattern

        if alias[-1].isalnum() or alias[-1] == "_":
            pattern += r"(?!\w)"

        return pattern



    
    def _build_pattern(self) -> regex.Pattern:
        patterns = []

        # 1. Protect existing canonical tokens
        canonicals = sorted(self.canonicals, key=lambda value: (-len(value), value))
        if canonicals:

            alternatives = "|".join(self._build_alias_pattern(value) for value in canonicals if value)
            if alternatives:
                patterns.append(f"(?P<canonical>{alternatives})")

        # 2. Known custom emoji aliases
        custom = sorted(self.custom_aliases, key=lambda value: (-len(value), value))
        if custom:

            alternatives = "|".join(self._build_alias_pattern(value) for value in custom if value)
            if alternatives:
                patterns.append(f"(?P<known_custom>(?i:{alternatives}))")

        # 3. Generic custom emoji
        patterns.append(f"(?P<custom>{self.CUSTOM_EMOJI})")

        # 4. Repeated emoticons
        patterns.append(f"(?P<repeated>{self.REPEATED_SMILE})")
        patterns.append(f"(?P<repeated_bracket>{self.REPEATED_BRACKET})")

        # 5. Unicode grapheme clusters
        patterns.append(f"(?P<unicode>{self.UNICODE_EMOJI})")

        # 6. Dictionary emoji and emoticon aliases
        aliases = sorted(self.emoji_aliases, key=lambda value: (-len(value), value))
        if aliases:

            alternatives = "|".join(self._build_alias_pattern(value) for value in aliases if value)
            if alternatives:
                patterns.append(f"(?P<alias>{alternatives})")

        return regex.compile("|".join(patterns))




    # ------------------------------------------------- CHUẨN HÓA EMOTICON KÉO DÀI
    def _normalize_emoticon(self, surface: str) -> str:

        # Exact dictionary match
        if surface in self.emoji_aliases:
            return self.emoji_aliases[surface]

        # Detect repeated character
        char = surface[-1]
        prefix = surface.rstrip(char)
        capped = prefix + char * self.MAX_REPEAT
        single = prefix + char

        # Search normalized variants
        for candidate in (capped, single):
            if candidate in self.emoji_aliases:
                return self.emoji_aliases[candidate]

        # Preserve unknown emoticon in reduced form
        return capped



    # -------------------------------------------------------------- TRA CỨU CANONICAL
    def _get_canonical(self, match: regex.Match) -> str:
        surface = match.group()
        groups = match.groupdict()

        if groups.get("canonical") is not None:
            return surface

        if (
            groups.get("known_custom") is not None
            or groups.get("custom") is not None
        ):
            return self.custom_aliases.get(surface.lower(), surface)

        if (
            groups.get("repeated") is not None
            or groups.get("repeated_bracket") is not None
        ):
            return self._normalize_emoticon(surface)

        return self.emoji_aliases.get(surface, surface)



    # ----------------------------------------------------------- XỬ LÝ CHÍNH
    def process(self, text: str, mapping: dict[str, str]) -> str:
        output = []
        cursor = 0
        previous = None
        repeat_count = 0

        for match in self.pattern.finditer(text):

            start, end = match.span()
            gap = text[cursor:start]

            # Always preserve unmatched text
            output.append(gap)
            canonical = self._get_canonical(match)

            # Reset repetition when ordinary text appears
            if gap.strip():
                previous = None
                repeat_count = 0

            # Count consecutive canonical values
            if canonical == previous:
                repeat_count += 1

            else:
                previous = canonical
                repeat_count = 1

            # Protect accepted emoji
            if repeat_count <= self.MAX_REPEAT:
                placeholder = mask_value(canonical, mapping)
                output.append(f" {placeholder} ")

            cursor = end

        # Append remaining text
        output.append(text[cursor:])
        return " ".join("".join(output).split())