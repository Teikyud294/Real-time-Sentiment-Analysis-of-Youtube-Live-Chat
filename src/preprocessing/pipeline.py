
from __future__ import annotations

from pathlib import Path

from src.preprocessing.dictionary import (
    Dictionary,
    normalize_domain,
)

from src.preprocessing.normalization.basic_cleaner import (
    TextCleaner,
)

from src.preprocessing.normalization.spans_protector import (
    PatternDetector,
    mask_spans,
)

from src.preprocessing.normalization.emoji_extractor import (
    EmojiExtractor,
)

from src.preprocessing.normalization.entity_resolver import (
    EntityResolver,
)

from src.preprocessing.normalization.de_elongator import (
    TextDeElongator,
)

from src.preprocessing.normalization.sticky_separator import (
    StickyTextSeparator,
)

from src.preprocessing.normalization.lexical_normalizer import (
    LexicalNormalizer,
)

from src.preprocessing.normalization.text_restorer import (
    TextRestorer,
)


class PreprocessingPipeline:

    def __init__(
        self,
        dictionary_dir: str | Path | None = None,
    ):

        # Shared dictionary resources
        self.dictionary = Dictionary(
            directory=dictionary_dir
        )

        # Basic cleaning and structural protection
        self.cleaner = TextCleaner()

        self.detector = PatternDetector()

        # Emoji normalization
        self.emoji = EmojiExtractor(
            self.dictionary.emoji_aliases,
            self.dictionary.custom_aliases,
        )

        # Domain normalization
        self.entity = EntityResolver(
            self.dictionary.entity_aliases
        )

        # Synchronize canonical conflicts
        entity_blocks = self.entity.blocked_aliases

        # Character recovery
        self.de_elongator = TextDeElongator(
            self.dictionary,
            entity_blocks,
        )

        # Sticky text segmentation
        self.sticky = StickyTextSeparator(
            self.dictionary,
            entity_blocks,
        )

        # Lexical normalization
        self.lexical = LexicalNormalizer(
            self.dictionary,
            entity_blocks,
        )

        # Finalization
        self.restorer = TextRestorer()

    def process(
        self,
        text: str,
        domain: str = "general",
    ) -> str:

        # Validate domain
        domain = normalize_domain(domain)

        if not isinstance(text, str):
            raise TypeError(
                "Message must be a string"
            )

        # Each message owns its mapping
        mapping: dict[str, str] = {}

        # =====================================
        # PHASE 1 — BASIC CLEANING
        # =====================================

        text = self.cleaner.clean(text)

        if not text:
            return ""

        # =====================================
        # PHASE 2 — PROTECTION
        # =====================================

        # 1. Protect structural patterns
        result = self.detector.detect(
            text,
            domain,
            include_numbers=False,
        )

        text = mask_spans(
            text,
            result.protected_spans,
            mapping,
        )

        # 2. Normalize and protect emojis
        text = self.emoji.process(
            text,
            mapping,
        )

        # 3. Domain entity first pass
        text = self.entity.resolve(
            text,
            domain,
            mapping,
        )

        # 4. Protect numeric structures
        result = self.detector.detect_numbers(
            text
        )

        text = mask_spans(
            text,
            result.protected_spans,
            mapping,
        )

        # =====================================
        # PHASE 3 — TEXT RECOVERY
        # =====================================

        # 5. Lowercase unprotected text
        text = text.lower()

        # Protect ambiguous multiword aliases
        text = self.lexical.protect_ambiguous(
            text,
            domain,
            mapping,
        )

        before_recovery = text

        # 6. Character de-elongation
        text = self.de_elongator.normalize(
            text,
            domain,
        )

        # 7. Sticky text segmentation
        text = self.sticky.separate(
            text,
            domain,
        )

        # 8. Conditional entity recovery
        if text != before_recovery:

            text = self.entity.resolve(
                text,
                domain,
                mapping,
            )

        # =====================================
        # PHASE 4 — LEXICAL NORMALIZATION
        # =====================================

        text = self.lexical.normalize(
            text,
            domain,
        )

        # =====================================
        # PHASE 5 — FINALIZATION
        # =====================================

        return self.restorer.restore(
            text,
            mapping,
        )


if __name__ == "__main__":

    pipeline = PreprocessingPipeline()

    samples = [
        (
            "1S hoặcbounboun chơi GRAKK hayyyyy 😊",
            "esports",
        ),
        (
            "V.League 1 cố lên nha 3-2",
            "football",
        ),
        (
            "Sơn Tùng M-TP hát hayquá mn ơi",
            "music",
        ),
        (
            "mn ko hojc à kkkkkk 😊😊😊",
            "general",
        ),
    ]

    for raw, domain in samples:

        cleaned = pipeline.process(
            raw,
            domain,
        )

        print(f"DOMAIN: {domain}")
        print(f"RAW:    {raw}")
        print(f"CLEAN:  {cleaned}")
        print("-" * 60)
