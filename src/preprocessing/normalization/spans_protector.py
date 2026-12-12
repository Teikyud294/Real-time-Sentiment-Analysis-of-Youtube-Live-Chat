from __future__ import annotations
from dataclasses import dataclass, field
import regex


@dataclass(frozen=True)
class ProtectedSpan:
    start: int
    end: int
    surface: str
    category: str
    canonical: str | None = None


@dataclass
class DetectionResult:
    protected_spans: list[ProtectedSpan] = field(default_factory=list)


# ------------------------------------------------------------------------ PHÁT HIỆN CẤU TRÚC CẦN BẢO VỆ
class PatternDetector:

    URL = regex.compile(
        r'(?:https?://|www\.)'
        r'[^\s<>"\uE000-\uF8FF'
        r'\p{Extended_Pictographic}'
        r'\p{Regional_Indicator}]+',
        regex.I
    )

    MENTION = regex.compile(
        r"(?<!\w)@[\p{L}\p{N}_]"
        r"[\p{L}\p{M}\p{N}_]*"
        r"(?:[.-][\p{L}\p{N}_]"
        r"[\p{L}\p{M}\p{N}_]*)*"
    )

    HASHTAG = regex.compile(
        r"(?<!\w)#[\p{L}\p{N}_]"
        r"[\p{L}\p{M}\p{N}_]*"
    )
    
    NUMBER = regex.compile(
        r"(?<![\w:])"
        r"(?<!\d[.,:/-])"
        r"(?>[+-]?\d+(?:[.,:/-]\d+)*%?)"
        r"(?!\w)"
    )


    def _detect(self, text: str, patterns) -> DetectionResult:
        spans = []

        for category, pattern in patterns:
            for match in pattern.finditer(text):
                start = match.start()
                surface = match.group()

                if category == "URL":
                    surface = surface.rstrip(".,!?;:")

                if not surface:
                    continue

                end = start + len(surface)

                # Reject overlapping spans
                if any(start < span.end and end > span.start for span in spans):
                    continue

                spans.append(ProtectedSpan(start, end, surface, category))

        spans.sort(key=lambda span: span.start)
        return DetectionResult(protected_spans=spans)


    
    def detect(self, text: str, domain: str = "general", include_numbers: bool = False) -> DetectionResult:
        patterns = [
            ("URL", self.URL),
            ("MENTION", self.MENTION),
            ("HASHTAG", self.HASHTAG),
        ]

        if include_numbers:
            patterns.append(("NUMBER", self.NUMBER))

        return self._detect(text, patterns)


    
    def detect_numbers(self, text: str) -> DetectionResult:
        return self._detect(text, [("NUMBER", self.NUMBER)])


# --------------------------------------------------------------------- CƠ CHẾ MASKING
PUA_START = 0xE000
PUA_END = 0xF8FF


def mask_value(value: str, mapping: dict[str, str]) -> str:
    
    codepoint = PUA_START + len(mapping)

    if codepoint > PUA_END:
        raise ValueError("Too many protected spans")

    placeholder = chr(codepoint)
    mapping[placeholder] = value

    return placeholder



def mask_spans(text: str, spans: list[ProtectedSpan], mapping: dict[str, str]) -> str:

    for span in sorted(spans, key=lambda span: span.start, reverse=True):

        value = (
            span.canonical
            if span.canonical is not None
            else span.surface
        )
        placeholder = mask_value(value, mapping)
        text = (text[:span.start] + placeholder + text[span.end:])

    return text



def restore_text(text: str, mapping: dict[str, str]) -> str:
    return "".join(mapping.get(char, char) for char in text)