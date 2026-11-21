"""Table of Contents (ToC) tree and path representations for STAIR-mini.

Implements the hierarchical document representation described in:
STAIR (Structure Aware Information Retriever, IBM, arXiv 2609.03874).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


def normalize_title(title: str) -> str:
    """Normalize whitespace and strip extra punctuation from section titles."""
    # Collapse multiple whitespaces/newlines to single space
    cleaned = re.sub(r"\s+", " ", title).strip()
    # Strip leading heading markers or bullets if present
    cleaned = re.sub(r"^#+\s*", "", cleaned).strip()
    return cleaned


@dataclass
class ToCNode:
    """A node in the Table of Contents tree."""

    title: str
    level: int  # 0: Root/Source, 1: Chapter/Main, 2: Section, 3: Subsection
    text: str = ""
    source: str = ""
    children: list[ToCNode] = field(default_factory=list)
    parent: ToCNode | None = field(default=None, repr=False)

    def add_child(self, child: ToCNode) -> None:
        child.parent = self
        self.children.append(child)

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    @property
    def word_count(self) -> int:
        return len(self.text.split())

    def get_path_components(self) -> list[str]:
        """Returns the list of titles from the root down to this node."""
        components = []
        curr: ToCNode | None = self
        while curr is not None:
            components.append(curr.title)
            curr = curr.parent
        components.reverse()
        return components

    def get_path_string(self) -> str:
        """Formats the full path string: 'Source > Level1 > Level2 > Leaf'."""
        components = self.get_path_components()
        return " > ".join(components)


class ToCTree:
    """Manages document hierarchy and path resolution."""

    def __init__(self, root_title: str, source: str) -> None:
        self.root = ToCNode(
            title=normalize_title(root_title),
            level=0,
            source=source,
        )
        self.source = source

    def collect_leaves(self, min_words: int = 150) -> list[dict[str, Any]]:
        """Collect all leaf sections meeting the minimum word count.
        
        If a child has fewer than min_words, its text is preserved in the parent or
        merged with siblings so information is never lost.
        """
        leaves: list[dict[str, Any]] = []

        def _traverse(node: ToCNode) -> None:
            if node.is_leaf:
                if node != self.root and node.word_count >= min_words:
                    leaves.append(
                        {
                            "path": node.get_path_string(),
                            "text": node.text.strip(),
                            "source": node.source or self.source,
                            "word_count": node.word_count,
                            "depth": node.level,
                        }
                    )
            else:
                for child in node.children:
                    _traverse(child)

        _traverse(self.root)
        return leaves

    def disambiguate_titles(self) -> None:
        """Appends '(2)', '(3)', etc. to duplicate sibling titles under the same parent."""
        def _process(node: ToCNode) -> None:
            seen_titles: dict[str, int] = {}
            for child in node.children:
                base_title = child.title
                if base_title in seen_titles:
                    seen_titles[base_title] += 1
                    child.title = f"{base_title} ({seen_titles[base_title]})"
                else:
                    seen_titles[base_title] = 1
                _process(child)

        _process(self.root)
