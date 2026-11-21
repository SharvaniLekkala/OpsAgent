# Design Decisions (DECISIONS.md)

This log records technical choices, simplifications, and architectural decisions taken during the development of STAIR-mini.

## Phase 1: Ingestion & ToC Construction
- **Corpus Selection**:
  1. *The Problems of Philosophy* by Bertrand Russell (Project Gutenberg #5827) - clean chapter structure.
  2. *The Prince* by Niccolò Machiavelli (Project Gutenberg #1232) - clean chapter structure.
  3. *FastAPI Tutorial* (Markdown documentation pages from FastAPI's official repository) - rich `#`, `##`, `###` headings.
  4. *Pydantic Concepts* (Markdown documentation pages from Pydantic's official repository) - rich `#`, `##`, `###` headings.
- **CDN / Fallback Download Strategy**:
  - Direct Gutenberg and raw GitHub downloads can be throttled or blocked by ISP DNS/Cloudflare in certain environments. Downloads use jsDelivr CDN mirrors (`cdn.jsdelivr.net/gh/...`) with resilient retry logic to ensure 100% deterministic reproducibility.
- **Section & Leaf Constraints**:
  - Hierarchy max depth is 3: `Source > Level1 > Level2` or `Source > Level1 > Level2 > Leaf`.
  - Sections with fewer than 150 words are coalesced into their parent / preceding sibling section so every leaf satisfies `>= 150` words.
  - Path formatting strips redundant whitespace and adds disambiguating numeric suffixes ` (2)`, ` (3)` if identical titles appear under the same parent.
