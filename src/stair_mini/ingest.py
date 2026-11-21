"""Data ingestion and parsing for STAIR-mini.

Downloads 4 structured corpora:
1. The Problems of Philosophy (Bertrand Russell) - Gutenberg #5827
2. The Prince (Niccolo Machiavelli) - Gutenberg #1232
3. FastAPI Tutorial - Markdown documentation
4. Pydantic Concepts - Markdown documentation

Parses each source into a ToC tree (max depth 3) with leaf sections >= 150 words,
formats paths as '<Source Title> > <Level1> > ... > <Leaf>',
and saves data/processed/sections.jsonl.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Ensure src/ is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stair_mini.toc import ToCNode, ToCTree, normalize_title

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"

# Sources configuration
GUTENBERG_SOURCES = [
    {
        "source": "The Problems of Philosophy",
        "author": "Bertrand Russell",
        "url": "https://cdn.jsdelivr.net/gh/GITenberg/The-Problems-of-Philosophy_5827@master/5827.txt",
        "filename": "problems_of_philosophy.txt",
    },
    {
        "source": "The Prince",
        "author": "Niccolo Machiavelli",
        "url": "https://cdn.jsdelivr.net/gh/GITenberg/The-Prince_1232@master/1232.txt",
        "filename": "the_prince.txt",
    },
]

FASTAPI_PAGES = [
    "first-steps.md",
    "path-params.md",
    "query-params.md",
    "body.md",
    "query-params-str-validations.md",
    "path-params-numeric-validations.md",
    "body-multiple-params.md",
    "body-fields.md",
    "body-nested-models.md",
    "declare-request-example-data.md",
    "extra-data-types.md",
    "cookie-params.md",
    "header-params.md",
    "response-model.md",
    "extra-models.md",
    "response-status-code.md",
    "form-data.md",
    "request-files.md",
    "request-forms-and-files.md",
    "handling-errors.md",
    "path-operation-configuration.md",
    "json-compatible-encoder.md",
    "body-updates.md",
    "middleware.md",
    "cors.md",
    "sql-databases.md",
    "bigger-applications.md",
    "background-tasks.md",
    "static-files.md",
    "testing.md",
    "debugging.md",
]

PYDANTIC_PAGES = [
    "models.md",
    "fields.md",
    "validators.md",
    "types.md",
    "serialization.md",
    "json_schema.md",
    "dataclasses.md",
    "strict_mode.md",
    "postponed_annotations.md",
    "conversion_table.md",
    "performance.md",
    "concepts.md",
    "config.md",
]


def download_file(url: str, dest_path: Path) -> str:
    """Download file if not present, caching locally."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return dest_path.read_text(encoding="utf-8", errors="ignore")

    logger.info("Downloading %s -> %s", url, dest_path)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=15) as resp:
        content = resp.read().decode("utf-8", errors="ignore")
    dest_path.write_text(content, encoding="utf-8")
    return content


def strip_gutenberg_decorations(text: str) -> str:
    """Remove Project Gutenberg header and footer licenses."""
    start_match = re.search(
        r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK[^\*]*\*\*\*",
        text,
        re.IGNORECASE,
    )
    end_match = re.search(
        r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK[^\*]*\*\*\*",
        text,
        re.IGNORECASE,
    )

    start_idx = start_match.end() if start_match else 0
    end_idx = end_match.start() if end_match else len(text)
    return text[start_idx:end_idx].strip()


def parse_gutenberg_book(
    title: str, text: str, source_name: str, min_words: int = 150
) -> ToCTree:
    """Parses a Project Gutenberg non-fiction book into chapters and sections.
    
    Structure:
      Source (Level 0)
        -> Chapter (Level 1)
          -> Section Part (Level 2, leaf)
    """
    tree = ToCTree(root_title=title, source=source_name)
    cleaned_text = strip_gutenberg_decorations(text)

    # Match CHAPTER headings: 'CHAPTER I. ...', 'CHAPTER 1 ...', etc.
    chapter_pattern = re.compile(
        r"(?:^|\n\n+)(CHAPTER\s+[IVXLCDM\d]+[^\n]*)(?:\n\n+)", re.IGNORECASE
    )
    splits = chapter_pattern.split(cleaned_text)

    # splits format: [preamble, chapter_header_1, chapter_body_1, chapter_header_2, ...]
    if len(splits) < 3:
        # Fallback if standard pattern doesn't match
        chapter_pattern = re.compile(r"(?:^|\n)(CHAPTER\s+[IVXLCDM\d]+[^\n]*)", re.IGNORECASE)
        splits = chapter_pattern.split(cleaned_text)

    for i in range(1, len(splits), 2):
        chap_header = normalize_title(splits[i])
        chap_body = splits[i + 1].strip() if i + 1 < len(splits) else ""

        # Clean out Gutenberg boilerplate if any slipped in
        if "PROJECT GUTENBERG" in chap_header.upper() or len(chap_body.split()) < 50:
            continue

        chap_node = ToCNode(title=chap_header, level=1, source=source_name)
        tree.root.add_child(chap_node)

        # Split chapter body into sections of >= min_words
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", chap_body) if p.strip()]
        current_section_text: list[str] = []
        current_word_count = 0
        part_idx = 1

        for p in paragraphs:
            current_section_text.append(p)
            current_word_count += len(p.split())

            # Once we accumulate sufficient text (e.g. 250-400 words), make it a section
            if current_word_count >= 250:
                sec_title = f"Part {part_idx}"
                full_sec_text = "\n\n".join(current_section_text).strip()
                if len(full_sec_text.split()) >= min_words:
                    sec_node = ToCNode(
                        title=sec_title,
                        level=2,
                        text=full_sec_text,
                        source=source_name,
                    )
                    chap_node.add_child(sec_node)
                    part_idx += 1
                current_section_text = []
                current_word_count = 0

        # Any remaining paragraphs
        if current_section_text:
            remaining_text = "\n\n".join(current_section_text).strip()
            remaining_words = len(remaining_text.split())
            if remaining_words >= min_words:
                sec_title = f"Part {part_idx}"
                sec_node = ToCNode(
                    title=sec_title,
                    level=2,
                    text=remaining_text,
                    source=source_name,
                )
                chap_node.add_child(sec_node)
            elif chap_node.children:
                # Merge into last section of chapter
                chap_node.children[-1].text += "\n\n" + remaining_text
            else:
                # Single section chapter
                sec_node = ToCNode(
                    title="Section 1",
                    level=2,
                    text=remaining_text,
                    source=source_name,
                )
                chap_node.add_child(sec_node)

    tree.disambiguate_titles()
    return tree


def parse_markdown_doc(
    root_title: str, pages: list[tuple[str, str]], source_name: str, min_words: int = 150
) -> ToCTree:
    """Parses a set of markdown files into a hierarchy:
    Source (Level 0) -> Page/Topic (Level 1) -> Section (Level 2) [-> Subsection (Level 3)]
    """
    tree = ToCTree(root_title=root_title, source=source_name)

    for page_name, content in pages:
        # Extract title from # or page_name
        lines = content.splitlines()
        page_title = page_name.replace(".md", "").replace("-", " ").title()
        body_start = 0

        for idx, line in enumerate(lines):
            if line.startswith("# "):
                cleaned = re.sub(r"\{#[^}]*\}", "", line[2:]).strip()
                if cleaned:
                    page_title = normalize_title(cleaned)
                body_start = idx + 1
                break

        page_node = ToCNode(title=page_title, level=1, source=source_name)
        tree.root.add_child(page_node)

        # Parse sections marked by ## or ###
        current_sec: ToCNode | None = None
        current_subsec: ToCNode | None = None
        sec_text: list[str] = []
        page_intro_text: list[str] = []

        def _flush(
            sub: ToCNode | None,
            sec: ToCNode | None,
            buf: list[str],
        ) -> None:
            if not buf:
                return
            text_block = "\n".join(buf).strip()
            if sub is not None:
                sub.text = text_block
            elif sec is not None:
                sec.text = text_block

        for line in lines[body_start:]:
            if line.startswith("## "):
                _flush(current_subsec, current_sec, sec_text)
                sec_text = []
                current_subsec = None
                raw_h2 = re.sub(r"\{#[^}]*\}", "", line[3:]).strip()
                current_sec = ToCNode(
                    title=normalize_title(raw_h2),
                    level=2,
                    source=source_name,
                )
                page_node.add_child(current_sec)
            elif line.startswith("### ") and current_sec is not None:
                _flush(current_subsec, current_sec, sec_text)
                sec_text = []
                raw_h3 = re.sub(r"\{#[^}]*\}", "", line[4:]).strip()
                current_subsec = ToCNode(
                    title=normalize_title(raw_h3),
                    level=3,
                    source=source_name,
                )
                current_sec.add_child(current_subsec)
            else:
                if current_sec is None:
                    page_intro_text.append(line)
                else:
                    sec_text.append(line)

        _flush(current_subsec, current_sec, sec_text)

        # If page had intro text >= min_words and no other sections, or create Overview
        if page_intro_text:
            intro_str = "\n".join(page_intro_text).strip()
            if len(intro_str.split()) >= min_words:
                intro_node = ToCNode(
                    title="Overview",
                    level=2,
                    text=intro_str,
                    source=source_name,
                )
                page_node.children.insert(0, intro_node)
                intro_node.parent = page_node

        # Coalesce sections with < min_words
        valid_children: list[ToCNode] = []
        for child in page_node.children:
            if child.is_leaf:
                if child.word_count >= min_words:
                    valid_children.append(child)
                elif valid_children:
                    # Append short section text to preceding sibling
                    valid_children[-1].text += f"\n\n### {child.title}\n{child.text}"
            else:
                # Child has subheadings (level 3)
                valid_subchildren: list[ToCNode] = []
                for sub in child.children:
                    if sub.word_count >= min_words:
                        valid_subchildren.append(sub)
                    elif valid_subchildren:
                        valid_subchildren[-1].text += f"\n\n#### {sub.title}\n{sub.text}"
                    elif child.text:
                        child.text += f"\n\n#### {sub.title}\n{sub.text}"
                child.children = valid_subchildren
                if child.children or child.word_count >= min_words:
                    valid_children.append(child)
        page_node.children = valid_children

    tree.disambiguate_titles()
    return tree


def run_ingestion(raw_dir: Path, output_file: Path, min_words: int = 150) -> list[dict[str, Any]]:
    """Runs ingestion across all 4 sources and saves data/processed/sections.jsonl."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    all_sections: list[dict[str, Any]] = []
    stats: dict[str, dict[str, Any]] = {}

    # Source 1 & 2: Gutenberg books
    for item in GUTENBERG_SOURCES:
        source_name = item["source"]
        dest = raw_dir / "books" / item["filename"]
        raw_text = download_file(item["url"], dest)
        tree = parse_gutenberg_book(
            title=source_name,
            text=raw_text,
            source_name=source_name,
            min_words=min_words,
        )
        leaves = tree.collect_leaves(min_words=min_words)
        all_sections.extend(leaves)
        stats[source_name] = {
            "leaf_count": len(leaves),
            "depths": [leaf["depth"] for leaf in leaves],
            "avg_words": sum(leaf["word_count"] for leaf in leaves) / max(len(leaves), 1),
        }

    # Source 3: FastAPI Tutorial
    fastapi_source = "FastAPI Tutorial"
    fastapi_pages_data: list[tuple[str, str]] = []
    for page in FASTAPI_PAGES:
        url = f"https://cdn.jsdelivr.net/gh/fastapi/fastapi@master/docs/en/docs/tutorial/{page}"
        dest = raw_dir / "fastapi" / page
        try:
            content = download_file(url, dest)
            fastapi_pages_data.append((page, content))
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            logger.warning("Failed to download FastAPI page %s: %s", page, err)

    tree_fastapi = parse_markdown_doc(
        root_title=fastapi_source,
        pages=fastapi_pages_data,
        source_name=fastapi_source,
        min_words=min_words,
    )
    leaves_fastapi = tree_fastapi.collect_leaves(min_words=min_words)
    all_sections.extend(leaves_fastapi)
    stats[fastapi_source] = {
        "leaf_count": len(leaves_fastapi),
        "depths": [leaf["depth"] for leaf in leaves_fastapi],
        "avg_words": sum(leaf["word_count"] for leaf in leaves_fastapi) / max(len(leaves_fastapi), 1),
    }

    # Source 4: Pydantic Concepts
    pydantic_source = "Pydantic Concepts"
    pydantic_pages_data: list[tuple[str, str]] = []
    for page in PYDANTIC_PAGES:
        url = f"https://cdn.jsdelivr.net/gh/pydantic/pydantic@main/docs/concepts/{page}"
        dest = raw_dir / "pydantic" / page
        try:
            content = download_file(url, dest)
            pydantic_pages_data.append((page, content))
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            logger.warning("Failed to download Pydantic page %s: %s", page, err)

    tree_pydantic = parse_markdown_doc(
        root_title=pydantic_source,
        pages=pydantic_pages_data,
        source_name=pydantic_source,
        min_words=min_words,
    )
    leaves_pydantic = tree_pydantic.collect_leaves(min_words=min_words)
    all_sections.extend(leaves_pydantic)
    stats[pydantic_source] = {
        "leaf_count": len(leaves_pydantic),
        "depths": [leaf["depth"] for leaf in leaves_pydantic],
        "avg_words": sum(leaf["word_count"] for leaf in leaves_pydantic) / max(len(leaves_pydantic), 1),
    }

    # Write output JSONL
    with output_file.open("w", encoding="utf-8") as f:
        for sec in all_sections:
            f.write(
                json.dumps(
                    {
                        "path": sec["path"],
                        "text": sec["text"],
                        "source": sec["source"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    logger.info("Ingestion complete. Total sections saved: %d", len(all_sections))
    print("\n" + "=" * 60)
    print("INGESTION SUMMARY & STATS:")
    print("=" * 60)
    for src, info in stats.items():
        min_d = min(info["depths"]) if info["depths"] else 0
        max_d = max(info["depths"]) if info["depths"] else 0
        print(f"Source: {src}")
        print(f"  Leaf count: {info['leaf_count']}")
        print(f"  Depth range: min={min_d}, max={max_d}")
        print(f"  Average word count: {info['avg_words']:.1f}")
    print("-" * 60)
    print(f"Total leaf sections: {len(all_sections)}")
    print(f"Output saved to: {output_file}")
    print("=" * 60 + "\n")

    return all_sections


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent.parent
    raw_path = base_dir / "data" / "raw"
    processed_path = base_dir / "data" / "processed" / "sections.jsonl"
    run_ingestion(raw_dir=raw_path, output_file=processed_path)
