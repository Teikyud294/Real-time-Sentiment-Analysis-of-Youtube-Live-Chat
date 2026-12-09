from __future__ import annotations
from collections import Counter
import regex

from src.preprocessing.normalization.spans_protector import restore_text


class TextRestorer:

    PUA = regex.compile(r"[\uE000-\uF8FF]")

    def restore(self, text: str, mapping: dict[str, str]) -> str:
        # 1. Count placeholders in current text
        actual = Counter(self.PUA.findall(text))

        # 2. Validate placeholder integrity
        expected = Counter(mapping.keys())

        if actual != expected:
            missing = expected - actual
            unexpected = actual - expected

            raise ValueError(
                "Invalid placeholder state: "
                f"missing={dict(missing)!r}, "
                f"unexpected={dict(unexpected)!r}"
            )

        # 3. Restore all protected values
        text = restore_text(text, mapping)

        # 4. Check for remaining placeholders
        if self.PUA.search(text):
            raise ValueError("Unrestored PUA placeholder detected")

        # 5. Final whitespace normalization
        return " ".join(text.split())
