"""Unit tests for Table of Contents (ToC) representations and ingestion parsing."""

import json
from pathlib import Path

from stair_mini.toc import ToCNode, ToCTree, normalize_title


def test_normalize_title():
    assert normalize_title("  ###  Chapter 1: The  Beginning   \n") == "Chapter 1: The Beginning"
    assert normalize_title("Intro\tto\nHashing") == "Intro to Hashing"


def test_toc_node_hierarchy_and_path():
    tree = ToCTree(root_title="My Book", source="Test Source")
    chap = ToCNode(title="Chapter 1", level=1, source="Test Source")
    tree.root.add_child(chap)

    sec = ToCNode(
        title="1.1 Overview",
        level=2,
        text=" ".join(["word"] * 160),
        source="Test Source",
    )
    chap.add_child(sec)

    assert sec.get_path_string() == "My Book > Chapter 1 > 1.1 Overview"
    assert sec.word_count == 160
    assert sec.is_leaf is True
    assert chap.is_leaf is False


def test_toc_disambiguation():
    tree = ToCTree(root_title="Documentation", source="Test")
    chap = ToCNode(title="Chapter", level=1)
    tree.root.add_child(chap)

    sec1 = ToCNode(title="Section", level=2)
    sec2 = ToCNode(title="Section", level=2)
    sec3 = ToCNode(title="Section", level=2)

    chap.add_child(sec1)
    chap.add_child(sec2)
    chap.add_child(sec3)

    tree.disambiguate_titles()

    assert sec1.title == "Section"
    assert sec2.title == "Section (2)"
    assert sec3.title == "Section (3)"


def test_collect_leaves_min_words():
    tree = ToCTree(root_title="Manual", source="Test")
    chap = ToCNode(title="Basics", level=1)
    tree.root.add_child(chap)

    short_sec = ToCNode(title="Short", level=2, text="Too short text")
    long_sec = ToCNode(title="Long", level=2, text=" ".join(["text"] * 200))
    chap.add_child(short_sec)
    chap.add_child(long_sec)

    leaves = tree.collect_leaves(min_words=150)
    assert len(leaves) == 1
    assert leaves[0]["path"] == "Manual > Basics > Long"
    assert leaves[0]["word_count"] == 200


def test_sections_jsonl_validity_if_present():
    jsonl_path = Path("data/processed/sections.jsonl")
    if not jsonl_path.exists():
        return  # Pass if not yet generated

    with jsonl_path.open("r", encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]

    assert 150 <= len(lines) <= 400, f"Expected 150-400 sections, got {len(lines)}"

    sources = set()
    for row in lines:
        assert "path" in row and "text" in row and "source" in row
        assert " > " in row["path"]
        parts = row["path"].split(" > ")
        # Depth between 2 and 4 parts (Source > Level1 [> Level2] [> Leaf])
        assert 2 <= len(parts) <= 4, f"Invalid depth for path: {row['path']}"
        # Word count >= 150
        words = len(row["text"].split())
        assert words >= 150, f"Section {row['path']} has only {words} words (< 150)"
        sources.add(row["source"])

    assert len(sources) == 4, f"Expected 4 distinct sources, found {sources}"
