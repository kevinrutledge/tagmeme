"""Unit tests for the hierarchical prose IR parser."""

from __future__ import annotations

from tagmeme.ir import parse_document, strip_non_prose


def test_strip_non_prose_removes_frontmatter_code_blocks_and_headings() -> None:
    raw = (
        "---\n"
        "title: Sample\n"
        "---\n\n"
        "# Heading One\n\n"
        "First prose sentence.\n\n"
        "```python\n"
        "x = 1 + 2\n"
        "```\n\n"
        "## Subheading\n\n"
        "Second prose sentence.\n"
    )

    cleaned = strip_non_prose(raw)

    assert "title: Sample" not in cleaned
    assert "Heading One" not in cleaned
    assert "x = 1 + 2" not in cleaned
    assert "First prose sentence." in cleaned
    assert "Second prose sentence." in cleaned


def test_parse_document_handles_empty_input() -> None:
    doc = parse_document("   \n\n  ")

    assert doc.paragraphs == ()
    assert doc.sentences == ()
    assert doc.word_count == 0


def test_parse_document_builds_paragraph_and_sentence_hierarchy() -> None:
    text = (
        "Because the cache expired, the worker rebuilt the index. The query latency dropped.\n\n"
        "On Tuesday, three shards finished early."
    )

    doc = parse_document(text)

    assert len(doc.paragraphs) == 2
    assert len(doc.sentences) == 3
    assert doc.paragraphs[0].index == 1
    assert doc.paragraphs[1].index == 2
    assert len(doc.paragraphs[0].sentences) == 2
    assert len(doc.paragraphs[1].sentences) == 1
    assert doc.sentences[0].index == 1
    assert doc.sentences[0].paragraph_index == 1
    assert doc.sentences[2].index == 3
    assert doc.sentences[2].paragraph_index == 2
    assert doc.sentences[0].clause_count >= 2
    assert doc.sentences[0].max_dependency_depth >= 2
    assert doc.word_count == sum(sentence.word_count for sentence in doc.sentences)
