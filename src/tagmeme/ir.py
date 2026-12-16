"""Hierarchical prose intermediate representation built from spaCy parses."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import spacy
from spacy.language import Language

__all__ = [
    "DEFAULT_SPACY_MODEL",
    "DocumentIR",
    "ParagraphNode",
    "SentenceNode",
    "TokenSpan",
    "parse_document",
    "strip_non_prose",
]

# Small English pipeline bundled as a wheel so installs stay self-contained.
DEFAULT_SPACY_MODEL = "en_core_web_sm"

# Cache up to four loaded pipelines to avoid reloading weights across documents.
PIPELINE_CACHE_LIMIT = 4

# Universal Dependencies labels that introduce subordinate or clausal complements.
SUBORDINATE_CLAUSE_DEPS = frozenset(
    {
        "advcl",
        "acl",
        "ccomp",
        "csubj",
        "csubjpass",
        "relcl",
        "xcomp",
    }
)

# Dependency labels marking the grammatical subject of a clause.
SUBJECT_DEPS = frozenset({"nsubj", "nsubjpass", "csubj", "csubjpass", "expl"})

# Clause-level boundary labels that stop a token from belonging to the main subject phrase.
NON_SUBJECT_OPENER_DEPS = frozenset(
    {
        "advcl",
        "advmod",
        "cc",
        "ccomp",
        "intj",
        "mark",
        "npadvmod",
        "parataxis",
        "prep",
    }
)

# Verbal POS tags used to distinguish coordinated clauses from coordinated noun phrases.
VERBAL_POS_TAGS = frozenset({"VERB", "AUX"})

# Patterns used by strip_non_prose to remove non-prose Markdown and YAML blocks.
FRONTMATTER_PATTERN = re.compile(r"\A---\n.*?\n---(?:\n+|\Z)", flags=re.DOTALL)
FENCED_BACKTICK_PATTERN = re.compile(r"^```[^\n]*\n.*?^```[ \t]*$", flags=re.DOTALL | re.MULTILINE)
FENCED_TILDE_PATTERN = re.compile(r"^~~~[^\n]*\n.*?^~~~[ \t]*$", flags=re.DOTALL | re.MULTILINE)
HTML_COMMENT_PATTERN = re.compile(r"<!--.*?-->", flags=re.DOTALL)
HEADING_LINE_PATTERN = re.compile(r"^[ \t]*#{1,6}[ \t]+.*$", flags=re.MULTILINE)
HORIZONTAL_RULE_PATTERN = re.compile(r"^[ \t]*(?:[-*_][ \t]*){3,}$", flags=re.MULTILINE)
TABLE_LINE_PATTERN = re.compile(r"^[ \t]*\|.*\|[ \t]*$", flags=re.MULTILINE)
IMAGE_LINE_PATTERN = re.compile(r"^[ \t]*!\[[^\]]*\]\([^)]*\)[ \t]*$", flags=re.MULTILINE)
BLOCKQUOTE_PREFIX_PATTERN = re.compile(r"^[ \t]*>[ \t]?", flags=re.MULTILINE)
MARKDOWN_LINK_PATTERN = re.compile(r"\[([^\]]+)\]\([^)]+\)")
PARAGRAPH_SPLIT_PATTERN = re.compile(r"\n[ \t]*\n+")


@dataclass(frozen=True)
class TokenSpan:
    """Immutable view of one parsed token inside a sentence.

    Attributes:
        text: Surface string of the token.
        lemma: Lowercased dictionary form assigned by spaCy.
        pos: Universal POS tag (for example ``NOUN``, ``VERB``, ``PUNCT``).
        dep: Syntactic dependency label linking the token to its head.
        head_offset: Zero-based index of the head token within the sentence.
        is_punct: Whether the token is punctuation.
        is_space: Whether the token is pure whitespace.
        like_num: Whether the token represents a number.
        ent_type: Named-entity type label, or an empty string if none.
    """

    text: str
    lemma: str
    pos: str
    dep: str
    head_offset: int
    is_punct: bool
    is_space: bool
    like_num: bool
    ent_type: str


@dataclass(frozen=True)
class SentenceNode:
    """Immutable representation of one sentence and its syntactic summary.

    Attributes:
        index: One-based sentence position across the full document.
        paragraph_index: One-based paragraph position containing this sentence.
        text: Cleaned sentence text.
        tokens: Ordered tuple of parsed tokens in the sentence.
        word_count: Count of non-punctuation, non-whitespace tokens.
        clause_count: Estimated number of finite and subordinate clauses.
        max_dependency_depth: Longest path from any token to the sentence root.
        opens_with_subject: Whether the sentence opens on its grammatical subject.
    """

    index: int
    paragraph_index: int
    text: str
    tokens: tuple[TokenSpan, ...]
    word_count: int
    clause_count: int
    max_dependency_depth: int
    opens_with_subject: bool


@dataclass(frozen=True)
class ParagraphNode:
    """Immutable representation of one paragraph of prose.

    Attributes:
        index: One-based paragraph position in the document.
        text: Cleaned paragraph text.
        sentences: Ordered sentences belonging to this paragraph.
        word_count: Total word count across the paragraph's sentences.
    """

    index: int
    text: str
    sentences: tuple[SentenceNode, ...]
    word_count: int


@dataclass(frozen=True)
class DocumentIR:
    """Hierarchical document tree shared across feature extraction and scoring.

    Attributes:
        raw_text: Original input text before non-prose stripping.
        cleaned_text: Prose-only text partitioned into paragraphs.
        paragraphs: Ordered paragraph nodes.
        sentences: Flattened ordered tuple of all sentence nodes.
        word_count: Total word count across the document.
    """

    raw_text: str
    cleaned_text: str
    paragraphs: tuple[ParagraphNode, ...]
    sentences: tuple[SentenceNode, ...]
    word_count: int


@lru_cache(maxsize=PIPELINE_CACHE_LIMIT)
def load_spacy_pipeline(model_name: str) -> Language:
    """Load and cache a spaCy pipeline by installed package name.

    Args:
        model_name: Name of the installed spaCy language package.

    Returns:
        Loaded spaCy ``Language`` pipeline.

    Raises:
        RuntimeError: If the requested spaCy model is not installed.
    """
    try:
        return spacy.load(model_name)
    except OSError as exc:
        message = (
            f"spaCy model '{model_name}' is not installed. "
            "Run `uv sync` to install the pinned en_core_web_sm wheel."
        )
        raise RuntimeError(message) from exc


def strip_non_prose(text: str) -> str:
    """Remove frontmatter, fenced code blocks, headings, tables, and HTML comments.

    Inline prose, inline code spans, and paragraph boundaries are preserved so
    downstream features can measure sentence rhythm and concrete anchors accurately.

    Args:
        text: Raw Markdown or plain-text document.

    Returns:
        Normalized prose text with paragraphs separated by blank lines.

    Example:
        >>> strip_non_prose("# Title\\n\\nFirst line.\\n")
        'First line.'
    """
    if not text or not text.strip():
        return ""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = FRONTMATTER_PATTERN.sub("", normalized)
    normalized = FENCED_BACKTICK_PATTERN.sub("", normalized)
    normalized = FENCED_TILDE_PATTERN.sub("", normalized)
    normalized = HTML_COMMENT_PATTERN.sub("", normalized)
    normalized = HEADING_LINE_PATTERN.sub("", normalized)
    normalized = HORIZONTAL_RULE_PATTERN.sub("", normalized)
    normalized = TABLE_LINE_PATTERN.sub("", normalized)
    normalized = IMAGE_LINE_PATTERN.sub("", normalized)
    normalized = BLOCKQUOTE_PREFIX_PATTERN.sub("", normalized)
    normalized = MARKDOWN_LINK_PATTERN.sub(r"\1", normalized)

    raw_paragraphs = PARAGRAPH_SPLIT_PATTERN.split(normalized.strip())
    kept_paragraphs: list[str] = []
    for raw_paragraph in raw_paragraphs:
        collapsed_lines = " ".join(line.strip() for line in raw_paragraph.splitlines() if line.strip())
        if collapsed_lines:
            kept_paragraphs.append(collapsed_lines)

    return "\n\n".join(kept_paragraphs)


def count_clauses(sentence_span: Any) -> int:
    """Estimate the number of clauses inside a parsed spaCy sentence span.

    Starts at 1 for the matrix clause and adds 1 for each subordinate clause or
    coordinated verbal predicate.
    """
    clause_total = 1

    for token in sentence_span:
        is_subordinate = token.dep_ in SUBORDINATE_CLAUSE_DEPS
        is_coordinated_verb = token.dep_ == "conj" and token.pos_ in VERBAL_POS_TAGS
        if is_subordinate or is_coordinated_verb:
            clause_total += 1

    return clause_total


def compute_max_dependency_depth(sentence_span: Any) -> int:
    """Compute the maximum number of dependency hops from any token to the root."""
    start_index = sentence_span.start
    end_index = sentence_span.end
    max_depth = 0
    step_limit = max(1, end_index - start_index)

    for token in sentence_span:
        if token.is_space or token.is_punct:
            continue

        depth = 0
        current = token
        steps = 0
        while current.head != current and steps < step_limit:
            head_index = current.head.i
            if head_index < start_index or head_index >= end_index:
                break
            depth += 1
            current = current.head
            steps += 1

        if depth > max_depth:
            max_depth = depth

    return max_depth


def sentence_opens_with_subject(sentence_span: Any) -> bool:
    """Return True when the first word of the sentence belongs to the main subject."""
    start_index = sentence_span.start
    end_index = sentence_span.end
    first_word = None

    for token in sentence_span:
        if not token.is_space and not token.is_punct:
            first_word = token
            break

    if first_word is None:
        return False

    current = first_word
    step_limit = max(1, end_index - start_index)
    steps = 0
    while steps < step_limit:
        if current.dep_ in SUBJECT_DEPS:
            # Reject subjects inside a fronted subordinate clause such as "When X fails, Y runs."
            head = current.head
            return bool(head.dep_ == "ROOT" or head.head == head)

        if current.dep_ in NON_SUBJECT_OPENER_DEPS or current.dep_ == "ROOT":
            return False

        if current.head == current:
            return False

        head_index = current.head.i
        if head_index < start_index or head_index >= end_index:
            return False

        current = current.head
        steps += 1

    return False


def build_token_spans(sentence_span: Any) -> tuple[TokenSpan, ...]:
    """Convert a spaCy sentence span into immutable ``TokenSpan`` records."""
    start_index = sentence_span.start
    end_index = sentence_span.end
    spans: list[TokenSpan] = []

    for token in sentence_span:
        head_offset = token.head.i - start_index
        if head_offset < 0 or head_offset >= (end_index - start_index):
            head_offset = token.i - start_index

        spans.append(
            TokenSpan(
                text=token.text,
                lemma=token.lemma_.lower(),
                pos=token.pos_,
                dep=token.dep_,
                head_offset=head_offset,
                is_punct=bool(token.is_punct),
                is_space=bool(token.is_space),
                like_num=bool(token.like_num),
                ent_type=token.ent_type_,
            )
        )

    return tuple(spans)


def parse_document(text: str, model_name: str = DEFAULT_SPACY_MODEL) -> DocumentIR:
    """Parse prose text into a hierarchical ``DocumentIR`` tree.

    Args:
        text: Raw plain-text or Markdown document.
        model_name: Installed spaCy pipeline name. Defaults to ``en_core_web_sm``.

    Returns:
        Immutable ``DocumentIR`` containing paragraphs, sentences, and token spans.

    Example:
        >>> doc = parse_document("The cache expired. The worker rebuilt it.")
        >>> len(doc.sentences)
        2
    """
    cleaned = strip_non_prose(text)
    if not cleaned:
        return DocumentIR(
            raw_text=text,
            cleaned_text="",
            paragraphs=(),
            sentences=(),
            word_count=0,
        )

    paragraph_texts = cleaned.split("\n\n")
    pipeline = load_spacy_pipeline(model_name)
    parsed_paragraphs = list(pipeline.pipe(paragraph_texts))

    paragraphs: list[ParagraphNode] = []
    all_sentences: list[SentenceNode] = []
    sentence_counter = 0

    for paragraph_offset, parsed_doc in enumerate(parsed_paragraphs):
        paragraph_index = paragraph_offset + 1
        paragraph_sentences: list[SentenceNode] = []

        for sentence_span in parsed_doc.sents:
            sentence_text = sentence_span.text.strip()
            if not sentence_text:
                continue

            token_spans = build_token_spans(sentence_span)
            word_count = sum(1 for token in token_spans if not token.is_punct and not token.is_space)
            if word_count == 0:
                continue

            sentence_counter += 1
            sentence_node = SentenceNode(
                index=sentence_counter,
                paragraph_index=paragraph_index,
                text=sentence_text,
                tokens=token_spans,
                word_count=word_count,
                clause_count=count_clauses(sentence_span),
                max_dependency_depth=compute_max_dependency_depth(sentence_span),
                opens_with_subject=sentence_opens_with_subject(sentence_span),
            )
            paragraph_sentences.append(sentence_node)
            all_sentences.append(sentence_node)

        if not paragraph_sentences:
            continue

        paragraph_words = sum(sentence.word_count for sentence in paragraph_sentences)
        paragraphs.append(
            ParagraphNode(
                index=paragraph_index,
                text=paragraph_texts[paragraph_offset],
                sentences=tuple(paragraph_sentences),
                word_count=paragraph_words,
            )
        )

    total_words = sum(sentence.word_count for sentence in all_sentences)
    return DocumentIR(
        raw_text=text,
        cleaned_text=cleaned,
        paragraphs=tuple(paragraphs),
        sentences=tuple(all_sentences),
        word_count=total_words,
    )
