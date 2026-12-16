"""Closed-form structural and surface feature extraction over ``DocumentIR``."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from tagmeme.ir import DocumentIR, SentenceNode

__all__ = [
    "FEATURE_NAMES",
    "FEATURE_SPECS",
    "FeatureReport",
    "FeatureSpec",
    "extract_features",
    "get_feature_spec",
]

# Scale factor for normalizing per-word counts into rates per 100 words.
RATE_PER_WORDS = 100.0

# Minimum word length for suffix-based nominalization detection to skip short stems like "action".
MIN_NOMINALIZATION_LENGTH = 7

# Suffixes that mark Latinate or abstract nominalizations in English prose.
NOMINALIZATION_SUFFIXES = (
    "tion",
    "sion",
    "ment",
    "ness",
    "ity",
    "ance",
    "ence",
    "ship",
    "ism",
)

# Common concrete technical nouns whose endings match NOMINALIZATION_SUFFIXES.
CONCRETE_NOUN_EXCLUSIONS = frozenset(
    {
        "document",
        "element",
        "environment",
        "fragment",
        "instance",
        "moment",
        "namespace",
        "reference",
        "section",
        "segment",
        "sentence",
        "sequence",
        "station",
        "version",
    }
)

# Single-word causal, contrastive, and conditional discourse connectives.
LOGICAL_CONNECTIVES = frozenset(
    {
        "although",
        "because",
        "consequently",
        "furthermore",
        "hence",
        "however",
        "instead",
        "moreover",
        "nevertheless",
        "nonetheless",
        "otherwise",
        "since",
        "therefore",
        "though",
        "thus",
        "unless",
        "whereas",
        "while",
        "yet",
    }
)

# Multi-word logical connective phrases counted once per occurrence in sentence text.
MULTIWORD_CONNECTIVES = (
    "as a result",
    "by contrast",
    "even though",
    "for instance",
    "in addition",
    "in contrast",
    "on the other hand",
    "so that",
)

# Named-entity categories treated as concrete factual anchors rather than abstract phrasing.
CONCRETE_ENTITY_TYPES = frozenset(
    {
        "CARDINAL",
        "DATE",
        "EVENT",
        "FAC",
        "GPE",
        "LAW",
        "LOC",
        "MONEY",
        "NORP",
        "ORDINAL",
        "ORG",
        "PERCENT",
        "PERSON",
        "PRODUCT",
        "QUANTITY",
        "TIME",
        "WORK_OF_ART",
    }
)

# Be-verb surface forms that complete an expletive opener ("There is...", "It was...").
BE_VERB_LEMMAS = frozenset({"be"})

# Regex patterns for surface punctuation and inline technical anchors.
EM_DASH_PATTERN = re.compile(r"—|--")
TRAILING_WHICH_PATTERN = re.compile(r",\s+which\b", flags=re.IGNORECASE)
INLINE_CODE_PATTERN = re.compile(r"`[^`\n]+`")


@dataclass(frozen=True)
class FeatureSpec:
    """Metadata describing one deterministic feature in the stylometric vector.

    Attributes:
        name: Stable machine identifier used in profiles and JSON output.
        category: Either ``"structural"`` or ``"surface"``.
        unit: Human-readable unit (for example ``"per 100 words"`` or ``"words"``).
        description: One-sentence explanation of what the feature measures.
    """

    name: str
    category: str
    unit: str
    description: str


FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    FeatureSpec(
        name="sentence_length_mean",
        category="structural",
        unit="words",
        description="Mean number of words per sentence.",
    ),
    FeatureSpec(
        name="sentence_length_std",
        category="structural",
        unit="words",
        description="Standard deviation of sentence word counts across the document.",
    ),
    FeatureSpec(
        name="paragraph_length_mean",
        category="structural",
        unit="sentences",
        description="Mean number of sentences per paragraph.",
    ),
    FeatureSpec(
        name="clause_density",
        category="structural",
        unit="clauses/sentence",
        description="Mean number of matrix, subordinate, and coordinated verbal clauses per sentence.",
    ),
    FeatureSpec(
        name="dependency_depth_mean",
        category="structural",
        unit="hops",
        description="Mean maximum dependency-tree depth per sentence.",
    ),
    FeatureSpec(
        name="subject_opening_ratio",
        category="structural",
        unit="ratio",
        description="Fraction of sentences opening on their grammatical subject.",
    ),
    FeatureSpec(
        name="logical_connective_rate",
        category="structural",
        unit="per 100 words",
        description="Causal, contrastive, and conditional connectives per 100 words.",
    ),
    FeatureSpec(
        name="nominalization_rate",
        category="structural",
        unit="per 100 words",
        description="Abstract nominalized nouns per 100 words.",
    ),
    FeatureSpec(
        name="concrete_referent_rate",
        category="structural",
        unit="per 100 words",
        description="Numbers, named entities, and inline code spans per 100 words.",
    ),
    FeatureSpec(
        name="em_dash_rate",
        category="surface",
        unit="per 100 words",
        description="Em dashes per 100 words.",
    ),
    FeatureSpec(
        name="semicolon_rate",
        category="surface",
        unit="per 100 words",
        description="Semicolons per 100 words.",
    ),
    FeatureSpec(
        name="colon_rate",
        category="surface",
        unit="per 100 words",
        description="Colons per 100 words.",
    ),
    FeatureSpec(
        name="expletive_opener_rate",
        category="surface",
        unit="ratio",
        description="Fraction of sentences opening with an expletive construction ('There is', 'It is').",
    ),
    FeatureSpec(
        name="trailing_which_rate",
        category="surface",
        unit="ratio",
        description="Fraction of sentences containing a non-restrictive ', which' clause.",
    ),
)

FEATURE_NAMES: tuple[str, ...] = tuple(spec.name for spec in FEATURE_SPECS)
FEATURE_SPEC_BY_NAME: dict[str, FeatureSpec] = {spec.name: spec for spec in FEATURE_SPECS}


@dataclass(frozen=True)
class FeatureReport:
    """Extracted feature vector paired with exact sentence locations.

    Attributes:
        word_count: Total words parsed in the document.
        sentence_count: Total sentences parsed in the document.
        paragraph_count: Total paragraphs parsed in the document.
        values: Mapping from feature name to scalar measurement.
        locations: Mapping from feature name to one-based sentence indices.
        vector: Ordered tuple of feature values matching ``FEATURE_NAMES``.
    """

    word_count: int
    sentence_count: int
    paragraph_count: int
    values: dict[str, float]
    locations: dict[str, tuple[int, ...]]
    vector: tuple[float, ...]


def get_feature_spec(name: str) -> FeatureSpec:
    """Look up the ``FeatureSpec`` for a registered feature name.

    Args:
        name: Feature identifier from ``FEATURE_NAMES``.

    Returns:
        Matching ``FeatureSpec`` metadata object.

    Raises:
        KeyError: If ``name`` is not a registered feature.
    """
    return FEATURE_SPEC_BY_NAME[name]


def sentence_has_expletive_opener(sentence: SentenceNode) -> bool:
    """Return True when a sentence opens with 'There <be>' or an expletive 'It <be>'."""
    words = [token for token in sentence.tokens if not token.is_punct and not token.is_space]
    if len(words) < 2:
        return False

    first = words[0]
    second = words[1]
    first_lower = first.text.lower()

    if first_lower == "there" and second.lemma in BE_VERB_LEMMAS:
        return True

    return first.dep == "expl" and second.lemma in BE_VERB_LEMMAS


def count_logical_connectives(sentence: SentenceNode) -> int:
    """Count explicit causal, contrastive, and conditional connectives in one sentence."""
    sentence_lower = sentence.text.lower()
    total = 0

    for phrase in MULTIWORD_CONNECTIVES:
        pattern = r"\b" + re.escape(phrase) + r"\b"
        total += len(re.findall(pattern, sentence_lower))

    for token in sentence.tokens:
        if token.is_punct or token.is_space:
            continue
        word = token.text.lower()
        is_named_connective = word in LOGICAL_CONNECTIVES
        is_causal_so = word == "so" and token.pos in {"CCONJ", "SCONJ", "ADV"}
        if is_named_connective or is_causal_so:
            total += 1

    return total


def count_nominalizations(sentence: SentenceNode) -> int:
    """Count abstract Latinate nominalizations in one sentence."""
    total = 0

    for token in sentence.tokens:
        if token.pos != "NOUN":
            continue
        lemma = token.lemma.lower()
        if len(lemma) < MIN_NOMINALIZATION_LENGTH:
            continue
        if lemma in CONCRETE_NOUN_EXCLUSIONS:
            continue
        if lemma.endswith(NOMINALIZATION_SUFFIXES):
            total += 1

    return total


def count_concrete_referents(sentence: SentenceNode) -> int:
    """Count numbers, named entities, and inline code spans in one sentence."""
    inline_code_count = len(INLINE_CODE_PATTERN.findall(sentence.text))
    entity_or_number_count = 0
    previous_entity = ""

    for token in sentence.tokens:
        if token.is_punct or token.is_space:
            previous_entity = ""
            continue

        current_entity = token.ent_type if token.ent_type in CONCRETE_ENTITY_TYPES else ""
        if current_entity:
            # Count each contiguous multi-token named entity once rather than once per token.
            if current_entity != previous_entity:
                entity_or_number_count += 1
            previous_entity = current_entity
            continue

        previous_entity = ""
        if token.like_num:
            entity_or_number_count += 1

    return inline_code_count + entity_or_number_count


def population_std(values: list[float]) -> float:
    """Compute population standard deviation for a non-empty list of floats."""
    if len(values) <= 1:
        return 0.0

    mean_value = sum(values) / len(values)
    squared_diffs = [(value - mean_value) ** 2 for value in values]
    variance = sum(squared_diffs) / len(values)
    return math.sqrt(variance)


def extreme_sentence_indices(
    sentences: tuple[SentenceNode, ...],
    scores: list[float],
    limit: int = 5,
) -> tuple[int, ...]:
    """Return one-based indices of sentences furthest from the mean for continuous metrics."""
    if not sentences or not scores:
        return ()

    mean_value = sum(scores) / len(scores)
    ranked = sorted(
        zip(sentences, scores, strict=True),
        key=lambda item: abs(item[1] - mean_value),
        reverse=True,
    )
    selected = [sentence.index for sentence, _ in ranked[:limit]]
    return tuple(sorted(selected))


def extract_features(document: DocumentIR) -> FeatureReport:
    """Extract all 14 closed-form structural and surface features from a ``DocumentIR``.

    Args:
        document: Parsed ``DocumentIR`` produced by ``parse_document``.

    Returns:
        ``FeatureReport`` with scalar values, aligned numeric vector, and one-based
        sentence locations for every feature.

    Example:
        >>> from tagmeme.ir import parse_document
        >>> report = extract_features(parse_document("The cache expired. Latency dropped."))
        >>> report.sentence_count
        2
    """
    if not document.sentences or document.word_count == 0:
        empty_values = dict.fromkeys(FEATURE_NAMES, 0.0)
        empty_locations: dict[str, tuple[int, ...]] = dict.fromkeys(FEATURE_NAMES, ())
        empty_vector = tuple(0.0 for _ in FEATURE_NAMES)
        return FeatureReport(
            word_count=0,
            sentence_count=0,
            paragraph_count=0,
            values=empty_values,
            locations=empty_locations,
            vector=empty_vector,
        )

    sentences = document.sentences
    sentence_count = len(sentences)
    paragraph_count = len(document.paragraphs)
    rate_scale = RATE_PER_WORDS / float(document.word_count)

    sentence_lengths = [float(sentence.word_count) for sentence in sentences]
    clause_counts = [float(sentence.clause_count) for sentence in sentences]
    dependency_depths = [float(sentence.max_dependency_depth) for sentence in sentences]

    subject_opener_hits: list[int] = []
    connective_hits: list[int] = []
    nominalization_hits: list[int] = []
    concrete_hits: list[int] = []
    em_dash_hits: list[int] = []
    semicolon_hits: list[int] = []
    colon_hits: list[int] = []
    expletive_hits: list[int] = []
    trailing_which_hits: list[int] = []

    connective_total = 0
    nominalization_total = 0
    concrete_total = 0
    em_dash_total = 0
    semicolon_total = 0
    colon_total = 0

    for sentence in sentences:
        if sentence.opens_with_subject:
            subject_opener_hits.append(sentence.index)

        sentence_connectives = count_logical_connectives(sentence)
        if sentence_connectives > 0:
            connective_total += sentence_connectives
            connective_hits.append(sentence.index)

        sentence_nominalizations = count_nominalizations(sentence)
        if sentence_nominalizations > 0:
            nominalization_total += sentence_nominalizations
            nominalization_hits.append(sentence.index)

        sentence_concrete = count_concrete_referents(sentence)
        if sentence_concrete > 0:
            concrete_total += sentence_concrete
            concrete_hits.append(sentence.index)

        sentence_em_dashes = len(EM_DASH_PATTERN.findall(sentence.text))
        if sentence_em_dashes > 0:
            em_dash_total += sentence_em_dashes
            em_dash_hits.append(sentence.index)

        sentence_semicolons = sentence.text.count(";")
        if sentence_semicolons > 0:
            semicolon_total += sentence_semicolons
            semicolon_hits.append(sentence.index)

        sentence_colons = sentence.text.count(":")
        if sentence_colons > 0:
            colon_total += sentence_colons
            colon_hits.append(sentence.index)

        if sentence_has_expletive_opener(sentence):
            expletive_hits.append(sentence.index)

        if TRAILING_WHICH_PATTERN.search(sentence.text):
            trailing_which_hits.append(sentence.index)

    sentence_length_mean = sum(sentence_lengths) / sentence_count
    sentence_length_std = population_std(sentence_lengths)
    paragraph_length_mean = sentence_count / max(1, paragraph_count)
    clause_density = sum(clause_counts) / sentence_count
    dependency_depth_mean = sum(dependency_depths) / sentence_count

    values: dict[str, float] = {
        "sentence_length_mean": sentence_length_mean,
        "sentence_length_std": sentence_length_std,
        "paragraph_length_mean": paragraph_length_mean,
        "clause_density": clause_density,
        "dependency_depth_mean": dependency_depth_mean,
        "subject_opening_ratio": len(subject_opener_hits) / sentence_count,
        "logical_connective_rate": connective_total * rate_scale,
        "nominalization_rate": nominalization_total * rate_scale,
        "concrete_referent_rate": concrete_total * rate_scale,
        "em_dash_rate": em_dash_total * rate_scale,
        "semicolon_rate": semicolon_total * rate_scale,
        "colon_rate": colon_total * rate_scale,
        "expletive_opener_rate": len(expletive_hits) / sentence_count,
        "trailing_which_rate": len(trailing_which_hits) / sentence_count,
    }

    paragraph_lead_indices = tuple(
        paragraph.sentences[0].index for paragraph in document.paragraphs if paragraph.sentences
    )

    locations: dict[str, tuple[int, ...]] = {
        "sentence_length_mean": extreme_sentence_indices(sentences, sentence_lengths),
        "sentence_length_std": extreme_sentence_indices(sentences, sentence_lengths),
        "paragraph_length_mean": paragraph_lead_indices,
        "clause_density": extreme_sentence_indices(sentences, clause_counts),
        "dependency_depth_mean": extreme_sentence_indices(sentences, dependency_depths),
        "subject_opening_ratio": tuple(subject_opener_hits),
        "logical_connective_rate": tuple(connective_hits),
        "nominalization_rate": tuple(nominalization_hits),
        "concrete_referent_rate": tuple(concrete_hits),
        "em_dash_rate": tuple(em_dash_hits),
        "semicolon_rate": tuple(semicolon_hits),
        "colon_rate": tuple(colon_hits),
        "expletive_opener_rate": tuple(expletive_hits),
        "trailing_which_rate": tuple(trailing_which_hits),
    }

    vector = tuple(values[name] for name in FEATURE_NAMES)
    return FeatureReport(
        word_count=document.word_count,
        sentence_count=sentence_count,
        paragraph_count=paragraph_count,
        values=values,
        locations=locations,
        vector=vector,
    )
