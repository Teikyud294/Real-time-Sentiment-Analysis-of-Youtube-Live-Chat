import re
import unicodedata


class TextCleaner:    
    
    WHITESPACE = re.compile(r"\s+")
    INVISIBLE = re.compile(r"[\u200B\uFEFF]")
    CONTROL = re.compile( r"[\x00-\x1F\x7F-\x9F]")
    PUA = re.compile(r"[\uE000-\uF8FF]")

    
    def clean(self, text: str) -> str:
        
        if not text:
            return ""

        if self.PUA.search(text):
            raise ValueError("Raw message contains reserved PUA characters")
        
        text = unicodedata.normalize("NFC", text)
        text = self.CONTROL.sub(" ", text)
        text = self.INVISIBLE.sub(" ", text)
        text = self.WHITESPACE.sub(" ", text)

        return text.strip()