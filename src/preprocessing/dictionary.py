from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import unicodedata
import regex
import json
import csv


DOMAINS = ("general", "esports", "football", "music")


def normalize_domain(domain: str) -> str:
    domain = domain.strip().lower()
    if domain not in DOMAINS:
        raise ValueError(f"Unknown domain: {domain!r}")

    return domain


def key(text: str) -> str:
    return unicodedata.normalize("NFC", text.strip()).lower()



class Dictionary:

    DOMAINS = DOMAINS
    FILES = {
        "esports": "EsportAOV.csv",
        "football": "FootballVN.csv",
        "music": "MusicEXSH.csv",
    }

    PRIORITY = {
        "TEENCODE": 300,
        "SLANG": 200,
        "ABBREVIATION": 100,
        "ABBRE": 100,
        "MEME": 0,
    }

    TONE_MARKS = frozenset({
        "\u0300",
        "\u0301",
        "\u0303",
        "\u0309",
        "\u0323",
    })

    VIETNAMESE_SYLLABLE = regex.compile(
        r"(?:ngh|ng|gh|gi|kh|ph|th|tr|"
        r"ch|nh|qu|[bcdđghklmnprstvx])?"
        r"[aăâeêioôơuưy]{1,3}"
        r"(?:ch|ng|nh|[cmnpt])?"
    )


    @staticmethod
    def _rows(path, fields):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)

            if set(reader.fieldnames or ()) != set(fields):
                raise ValueError(
                    f"{path}: invalid CSV header "
                    f"{reader.fieldnames}"
                )

            yield from reader



    def _load_standard(self, filename: str) -> frozenset[str]:
        result = set()
        for row in self._rows(self.directory / filename, ("text", "domains")):

            domain = normalize_domain(row["domains"])
            if domain != "general":
                raise ValueError(
                    f"Unexpected standard domain "
                    f"in {filename}"
                )

            word = key(row["text"])
            if word:
                result.add(word)

        return frozenset(result)



    def _load_mapping(self, filename: str, case_sensitive: bool = False):
        result = []
        fields = ("surface_forms", "canonical", "category", "domains")

        for row in self._rows(self.directory / filename, fields):

            # 1. Parse JSON arrays
            surfaces = json.loads(row["surface_forms"])
            domains = json.loads(row["domains"])

            # 2. Validate input
            if (
                not isinstance(surfaces, list)
                or not surfaces
                or not all(isinstance(s, str) and s.strip() for s in surfaces)
                or not isinstance(domains, list)
                or not domains
                or not all(isinstance(d, str) for d in domains)
            ):
                raise ValueError(f"Invalid JSON arrays in {filename}: {row!r}")

            # 3. Normalize canonical
            canonical = unicodedata.normalize("NFC", row["canonical"].strip())

            if not canonical:
                raise ValueError(f"Empty canonical in {filename}")

            # 4. Normalize surface forms
            surfaces = tuple(
                unicodedata.normalize("NFC", surface.strip())
                if case_sensitive
                else key(surface)
                for surface in surfaces
            )

            # 5. Normalize domains
            domains = tuple(normalize_domain(domain) for domain in domains)

            # 6. Normalize category
            category = row["category"].strip().upper()

            # 7. Store entry
            result.append((surfaces, canonical, domains, category))

        return result


    
    
    def _compile_aliases(
        self, rows, priorities=None, 
        source: str = "", policy: str = "strict"
    ) -> dict[str, dict[str, str | None]]:

        if policy not in {"strict", "priority"}:
            raise ValueError(f"Invalid conflict policy: {policy}")

        priorities = priorities or {}
        candidates = defaultdict(set)

        # 1. Collect candidates
        for surfaces, canonical, domains, category in rows:
            priority = priorities.get(category, 0)
            
            for domain in domains:
                for surface in surfaces:
                    candidates[(domain, surface)].add((priority, canonical))

        # 2. Initialize mappings
        result = {
            domain: {}
            for domain in self.DOMAINS
        }

        # 3. Resolve candidates
        for (domain, surface), values in candidates.items():

            all_canonicals = { canonical for _, canonical in values }
            highest = max(priority for priority, _ in values)
            top_canonicals = { canonical for priority, canonical in values if priority == highest }

            # Case 1: Unique canonical
            if len(all_canonicals) == 1:
                selected = next(iter(all_canonicals))
                reason = "UNIQUE"

            # Case 2: Resolve by priority
            elif (policy == "priority" and len(top_canonicals) == 1):
                selected = next(iter(top_canonicals))
                reason = "PRIORITY"

            # Case 3: Unresolved conflict
            else:
                selected = None
                reason = "AMBIGUOUS"

            result[domain][surface] = selected

            # 4. Record conflicts automatically
            if len(all_canonicals) > 1:
                self.conflicts.append({
                    "source": source,
                    "domain": domain,
                    "surface": surface,
                    "canonicals": sorted(all_canonicals),
                    "selected": selected,
                    "reason": reason,
                })

        return result




    def _build_entity_aliases(self):
        return self._compile_aliases(rows=self.domain_rows, source="ENTITY", policy="strict")

    def _build_lexical_aliases(self):
        return self._compile_aliases(
            rows=self.lexical_rows, priorities=self.PRIORITY, source="LEXICAL", policy="priority"
        )


    def _propagate_entity_blocks(self):
        general = self.entity_aliases["general"]
        for domain in self.DOMAINS:
            effective_entities = {
                **general,
                **self.entity_aliases[domain],
            }

            for surface, canonical in effective_entities.items():
                if canonical is None:
                    self.lexical_aliases[domain][surface] = None


    def _build_emoji_aliases(self):
        emoji_rows = []
        custom_rows = []

        for row in self.emoji_rows:
            surfaces, canonical, domains, category = row

            # Current design uses shared emoji mappings.
            if set(domains) != {"general"}:
                raise ValueError(f"Unsupported emoji domains: {domains}")

            if "CUSTOM" in category:
                custom_rows.append((tuple(key(s) for s in surfaces), canonical, domains, category))

            else:
                emoji_rows.append(row)

        if not custom_rows:
            raise ValueError("No custom emoji category detected")

        emoji_maps = self._compile_aliases(rows=emoji_rows, source="EMOJI")
        custom_maps = self._compile_aliases(rows=custom_rows, source="CUSTOM_EMOJI")
        
        emoji_aliases = {
            surface: canonical
            for surface, canonical
            in emoji_maps["general"].items()
            if canonical is not None
        }

        custom_aliases = {
            surface: canonical
            for surface, canonical
            in custom_maps["general"].items()
            if canonical is not None
        }

        return emoji_aliases, custom_aliases



    def _detect_vocabulary_conflicts(self, mappings, vocabulary, source: str):
        for domain, aliases in mappings.items():
            for surface, canonical in aliases.items():
                if canonical is None:
                    continue

                # Ignore identity mappings
                if surface == key(canonical):
                    continue

                # Detect potential vocabulary conflict
                if surface in vocabulary:
                    self.conflicts.append({
                        "source": source,
                        "domain": domain,
                        "surface": surface,
                        "canonicals": [
                            surface,
                            canonical
                        ],
                        "selected": canonical,
                        "reason": "VOCABULARY_OVERLAP"
                    })


    def _build_ambiguous_aliases(self):
        result = {}

        for domain in self.DOMAINS:
            entities = {
                **self.entity_aliases["general"],
                **self.entity_aliases[domain],
            }

            lexical = {
                **self.lexical_aliases["general"],
                **self.lexical_aliases[domain],
            }

            result[domain] = frozenset(
                surface
                for surface, canonical
                in entities.items()
                if canonical is None
            ) | frozenset(
                surface
                for surface, canonical
                in lexical.items()
                if canonical is None
            )

        return result


    @classmethod
    def _strip_tone(cls, word: str) -> str:
        decomposed = unicodedata.normalize("NFD", word)
        result = "".join(char for char in decomposed if char not in cls.TONE_MARKS)

        return unicodedata.normalize("NFC", result)
    

    @classmethod
    def _is_vietnamese_syllable(cls, word: str) -> bool:
        word = key(word)

        # Only single alphabetic tokens
        if not word.isalpha():
            return False

        # A syllable cannot have multiple tone marks
        decomposed = unicodedata.normalize("NFD", word)
        tone_count = sum(char in cls.TONE_MARKS for char in decomposed)

        if tone_count > 1:
            return False

        # Remove tone, preserve vowel structure
        base = cls._strip_tone(word)

        return (cls.VIETNAMESE_SYLLABLE.fullmatch(base) is not None)


    def _prepare_base_vocabularies(self):
        self.vietnamese_vocab = frozenset(
            word
            for word in self.vn_standard
            if self._is_vietnamese_syllable(word)
        )

        self.split_vocab = self.vietnamese_vocab
        self.protected_vocab = (self.vn_standard | self.en_standard)
        self.sticky_protected_vocab = (self.protected_vocab)



    def _apply_vocabulary_guard(self):
        for domain, aliases in self.entity_aliases.items():
            for surface, canonical in aliases.items():
                if canonical is None:
                    continue

                # Identity mapping is safe
                if surface == key(canonical):
                    continue

                # Check Vietnamese vocabulary overlap
                if surface in self.vietnamese_vocab:
                    self.conflicts.append({
                        "source": "ENTITY",
                        "domain": domain,
                        "surface": surface,
                        "canonicals": [
                            surface,
                            canonical
                        ],
                        "selected": None,
                        "reason": "VOCABULARY_OVERLAP",
                    })

                    aliases[surface] = None


    @staticmethod
    def _effective_mapping(mappings, domain: str):
        return { **mappings["general"], **mappings[domain] }



    def _prepare_domain_vocabularies(self):
        self.domain_vocab = {}
        self.domain_protected_vocab = {}
        self.recovery_vocab_by_domain = {}

        # Shared recovery candidates
        base_recovery = (
            self.vietnamese_vocab
            | frozenset(word for word in self.en_standard if word.isalpha())
        )

        for domain in self.DOMAINS:
            entities = self._effective_mapping(self.entity_aliases, domain)
            lexical = self._effective_mapping(self.lexical_aliases, domain)
            ambiguous = self.ambiguous_aliases[domain]

            # 1. Accepted entity aliases
            entity_words = {
                surface
                for surface, canonical in entities.items()
                if canonical is not None
                and surface.isalpha()
                and surface not in ambiguous
            }

            # 2. Accepted entity canonicals
            entity_canonicals = {
                key(canonical)
                for canonical in entities.values()
                if canonical is not None
                and canonical.isalpha()
                and key(canonical) not in ambiguous
            }

            # 3. Accepted lexical aliases
            lexical_words = {
                surface
                for surface, canonical in lexical.items()
                if canonical is not None
                and surface.isalpha()
                and surface not in ambiguous
            }

            # 4. Vocabulary for segmentation
            self.domain_vocab[domain] = frozenset(
                word
                for word in (entity_words | entity_canonicals)
                if len(word) >= 3
            )

            # 5. Protect recognized and ambiguous tokens
            self.domain_protected_vocab[domain] = (
                frozenset(entities)
                | frozenset(lexical)
                | frozenset(entity_canonicals)
                | ambiguous
            )

            # 6. Recovery candidates for de-elongation
            self.recovery_vocab_by_domain[domain] = (
                base_recovery
                | entity_words
                | entity_canonicals
                | lexical_words
            ) - ambiguous


    def _prepare_trusted_phrases(self):
        phrases = set()

        for surface, canonical in (self.lexical_aliases["general"].items()):
            if canonical is None:
                continue

            if not surface.isascii():
                continue

            parts = surface.split()

            if len(parts) < 2:
                continue

            if not all(part in self.split_vocab for part in parts):
                continue

            phrases.add(" ".join(parts))

        self.trusted_phrases = frozenset(phrases)


    def _prepare_vocabularies(self):
    # 1. Build base vocabularies
        self._prepare_base_vocabularies()

        # 2. Detect and block vocabulary conflicts
        self._apply_vocabulary_guard()

        # 3. Record lexical vocabulary overlaps
        self._detect_vocabulary_conflicts(self.lexical_aliases, self.protected_vocab, source="LEXICAL")

        # 4. Propagate newly blocked entity aliases
        self._propagate_entity_blocks()

        # 5. Rebuild ambiguous aliases
        self.ambiguous_aliases = (self._build_ambiguous_aliases())

        # 6. Prepare domain resources
        self._prepare_domain_vocabularies()

        # 7. Prepare trusted phrases
        self._prepare_trusted_phrases()



    def __init__(self, directory: str | Path | None = None):

        TONE_MARKS = frozenset({"\u0300", "\u0301", "\u0303", "\u0309", "\u0323"})
        VIETNAMESE_SYLLABLE = regex.compile(
            r"(?:ngh|ng|gh|gi|kh|ph|th|tr|"
            r"ch|nh|qu|[bcdđghklmnprstvx])?"
            r"[aăâeêioôơuưy]{1,3}"
            r"(?:ch|ng|nh|[cmnpt])?"
        )

    # 1. Dictionary directory
        self.directory = (
            Path(directory)
            if directory is not None
            else Path(__file__).resolve().parents[2]
            / "data" / "dictionaries"
        )

        # 2. Conflict storage
        self.conflicts = []

        # 3. Load standard vocabulary
        self.vn_standard = self._load_standard("VnStandard.csv")
        self.en_standard = self._load_standard("EngStandard.csv")

        # 4. Load domain entries
        self.domain_rows = []
        for domain, filename in self.FILES.items():
            rows = self._load_mapping(filename)

            if any(row[2] != (domain,) for row in rows):
                raise ValueError(f"Unexpected domains in {filename}")

            self.domain_rows.extend(rows)

        # 5. Load lexical entries
        self.lexical_rows = self._load_mapping("Teencode.csv")

        # 6. Load emoji entries
        self.emoji_rows = self._load_mapping("Emoji.csv", case_sensitive=True)

        self.entity_aliases = (self._build_entity_aliases())
        self.lexical_aliases = (self._build_lexical_aliases())
        (self.emoji_aliases, self.custom_aliases) = self._build_emoji_aliases()
        self._prepare_vocabularies()