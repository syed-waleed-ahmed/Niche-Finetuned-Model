"""Load and chunk the official FastAPI documentation.

The docs are Markdown in the FastAPI repository (``docs/en/docs``) with code
examples pulled in from ``docs_src`` by include directives. This module downloads
a pinned release, resolves those includes so each page is self-contained, and
splits pages into heading-scoped chunks. It feeds both the retrieval index and the
synthetic dataset generator, so both see the same source of truth.
"""

from __future__ import annotations

import importlib.metadata
import io
import logging
import re
import tarfile
import textwrap
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

log = logging.getLogger(__name__)

DOCS_BASE_URL = "https://fastapi.tiangolo.com/"
# The release that new training rows are drafted from (datagen.py). The index follows the
# installed version instead, see installed_fastapi_ref().
DEFAULT_FASTAPI_REF = "0.162.5"

# Longest passage. The prompt has room for one of this size, so none has to be cut there.
MAX_CHUNK_CHARS = 1200

# Pages about the project, its community and the documentation itself. They answer no
# question about using FastAPI, but would be found for one: the front page and the page of
# contributors name everything. The reference pages are generated on the website, so in
# the repository they say no more than where to import from; api_cards.py covers them.
_LEFT_OUT = {
    "_llm-test.md",
    "contributing.md",
    "editor-support.md",
    "external-links.md",
    "fastapi-people.md",
    "help-fastapi.md",
    "index.md",
    "management-tasks.md",
    "management.md",
    "newsletter.md",
    "project-generation.md",
    "reference",
    "release-notes.md",
    "translation-banner.md",
    "translations.md",
}

# {* ../../docs_src/first_steps/tutorial001.py ln[1:9,20] hl[3] *}  and  {!../../docs_src/x.py!}
_INCLUDE_NEW = re.compile(r"\{\*\s*(?P<path>[^\s*]+)(?P<options>[^*]*)\*\}")
_INCLUDE_LINES = re.compile(r"\bln\[([\d:,\s]+)\]")
_INCLUDE_OLD = re.compile(r"\{!\s*(?P<path>[^\s!]+)\s*!\}")
_ADMONITION = re.compile(r"^///\s*(\w+)?\s*(?:\|\s*(.*))?$", re.MULTILINE)
_HTML_TAG = re.compile(r"</?(?:abbr|span|div|img|a|br|details|summary)\b[^>]*>", re.IGNORECASE)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
# mkdocstrings directives on the reference pages ("::: fastapi.Depends", optionally
# followed by an indented options block) render the API reference on the website. As
# text they carry no content, and the model copied them into answers.
_MKDOCSTRINGS = re.compile(r"^:::[ \t]+\S[^\n]*(?:\n[ \t]+[^\n]*)*", re.MULTILINE)
_HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*(?:\{[^}]*\})?\s*$", re.MULTILINE)
_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})([^\n]*)$", re.MULTILINE)


@dataclass(frozen=True)
class DocPage:
    url: str
    title: str
    markdown: str


@dataclass(frozen=True)
class DocChunk:
    url: str
    heading: str
    text: str


def installed_fastapi_ref() -> str:
    """The release whose documentation fits the FastAPI of this environment.

    In the production image that is the version of the serving lock.
    """
    return importlib.metadata.version("fastapi")


def download_fastapi_repo(ref: str, dest: Path) -> Path:
    """Download and safely extract the docs and examples of a FastAPI release.

    Only ``docs/en/docs`` and ``docs_src`` are extracted. Returns the repository root.
    """
    dest.mkdir(parents=True, exist_ok=True)
    url = f"https://codeload.github.com/fastapi/fastapi/tar.gz/refs/tags/{ref}"
    log.info("Downloading %s", url)
    with urllib.request.urlopen(url, timeout=120) as resp:
        payload = resp.read()
    root_name = None
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
        members = []
        for member in tar.getmembers():
            parts = PurePosixPath(member.name).parts
            if not parts:
                continue
            root_name = root_name or parts[0]
            rel = parts[1:]
            keep = rel[:3] == ("docs", "en", "docs") or rel[:1] == ("docs_src",)
            if keep and (member.isfile() or member.isdir()):
                members.append(member)
        tar.extractall(dest, members=members, filter="data")
    if root_name is None:
        raise RuntimeError(f"Empty archive from {url}")
    return dest / root_name


def _resolve_include(raw_path: str, repo_root: Path) -> str | None:
    marker = "docs_src/"
    idx = raw_path.find(marker)
    if idx < 0:
        return None
    target = repo_root / "docs_src" / raw_path[idx + len(marker) :]
    try:
        return target.read_text(encoding="utf-8").rstrip()
    except OSError:
        return None


def _shown_lines(code: str, options: str) -> str:
    """The lines of an example that the page shows (``ln[1:9,20]``), or all of them."""
    match = _INCLUDE_LINES.search(options)
    if not match:
        return code
    lines = code.split("\n")
    parts = []
    for item in match.group(1).split(","):
        first, _, last = item.strip().partition(":")
        if first:
            parts.append("\n".join(lines[int(first) - 1 : int(last or first)]).strip("\n"))
    return "\n\n# ...\n\n".join(part for part in parts if part) or code


def clean_markdown(markdown: str, repo_root: Path | None = None) -> str:
    """Resolve code includes and strip site-only markup."""

    def _sub(match: re.Match[str]) -> str:
        code = _resolve_include(match.group("path"), repo_root) if repo_root else None
        if not code:
            return ""
        # A complete example is worth more than the lines the page points at, if it fits.
        if len(code) > MAX_CHUNK_CHARS - 100:
            code = _shown_lines(code, match.group("options"))
        return f"```python\n{code}\n```"

    text = _HTML_COMMENT.sub("", markdown)
    text = _MKDOCSTRINGS.sub("", text)
    text = _INCLUDE_NEW.sub(_sub, text)
    # Old-style includes sit inside an existing code fence; insert the code only.
    text = _INCLUDE_OLD.sub(
        lambda m: (_resolve_include(m.group("path"), repo_root) or "") if repo_root else "",
        text,
    )
    text = _ADMONITION.sub(
        lambda m: f"{(m.group(2) or m.group(1) or '').strip()}:" if m.group(1) else "", text
    )
    text = _HTML_TAG.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def page_url(rel_path: PurePosixPath) -> str:
    stem = rel_path.with_suffix("")
    if stem.name == "index":
        stem = stem.parent
    path = "" if str(stem) in ("", ".") else f"{stem.as_posix()}/"
    return DOCS_BASE_URL + path


def _code_spans(text: str) -> list[tuple[int, int]]:
    """Where the code blocks of a page start and end, fences included."""
    code: list[tuple[int, int]] = []
    fence = ""
    start = 0
    for match in _FENCE.finditer(text):
        if not fence:
            fence, start = match.group(1), match.start()
        elif match.group(1).startswith(fence) and not match.group(2).strip():
            code.append((start, match.end()))
            fence = ""
    if fence:
        code.append((start, len(text)))
    return code


def _headings(text: str) -> list[re.Match[str]]:
    """The headings of a page. A comment in a code block (``# Create it``) is not one."""
    code = _code_spans(text)
    return [
        heading
        for heading in _HEADING.finditer(text)
        if not any(begin <= heading.start() < end for begin, end in code)
    ]


def load_doc_pages(repo_root: Path) -> list[DocPage]:
    docs_dir = repo_root / "docs" / "en" / "docs"
    pages: list[DocPage] = []
    for md in sorted(docs_dir.rglob("*.md")):
        rel = PurePosixPath(md.relative_to(docs_dir).as_posix())
        if rel.parts[0] in _LEFT_OUT:
            continue
        text = clean_markdown(md.read_text(encoding="utf-8"), repo_root)
        if len(text) < 200:
            continue
        headings = _headings(text)
        title = headings[0].group(2).strip() if headings else rel.stem
        pages.append(DocPage(url=page_url(rel), title=title, markdown=text))
    return pages


def _split_sections(page: DocPage) -> list[tuple[str, str]]:
    """Split a page into (heading path, body) sections at ## / ### headings."""
    sections: list[tuple[str, str]] = []
    matches = _headings(page.markdown)
    if not matches:
        return [(page.title, page.markdown)]
    stack: list[tuple[int, str]] = []
    preamble = page.markdown[: matches[0].start()].strip()
    if preamble:
        sections.append((page.title, preamble))
    for i, match in enumerate(matches):
        level, title = len(match.group(1)), match.group(2).strip()
        stack = [(lvl, t) for lvl, t in stack if lvl < level] + [(level, title)]
        end = matches[i + 1].start() if i + 1 < len(matches) else len(page.markdown)
        body = page.markdown[match.end() : end].strip()
        if body:
            sections.append((" > ".join(t for _, t in stack), body))
    return sections


def split_blocks(text: str) -> list[str]:
    """The paragraphs and the code blocks of ``text``. A code block is always whole."""
    blocks: list[str] = []
    end = 0
    for start, stop in [*_code_spans(text), (len(text), len(text))]:
        paragraphs = (p.strip("\n") for p in re.split(r"\n\s*\n", text[end:start]))
        blocks += [p for p in paragraphs if p.strip()]
        if text[start:stop].strip():
            blocks.append(text[start:stop])
        end = stop
    return blocks


def is_code(block: str) -> bool:
    return _FENCE.match(block) is not None


_CutRule = Callable[[list[str], int], bool]  # may a piece end before line i?


def _between_statements(lines: list[str], i: int) -> bool:
    return not lines[i - 1].strip() and not lines[i][:1].isspace()


def _after_empty_line(lines: list[str], i: int) -> bool:
    return not lines[i - 1].strip()


def _anywhere(lines: list[str], i: int) -> bool:
    return True


def _cut(text: str, max_chars: int, rules: list[_CutRule]) -> list[str]:
    """Pieces of at most ``max_chars``, cut by the first rule that makes them short enough."""
    if len(text) <= max_chars or not rules:
        return [text]
    lines = text.split("\n")
    groups = [lines[0]]
    for i in range(1, len(lines)):
        if rules[0](lines, i):
            groups.append(lines[i])
        else:
            groups[-1] += "\n" + lines[i]
    pieces: list[str] = []
    for group in groups:
        if pieces and len(pieces[-1]) + 1 + len(group) <= max_chars:
            pieces[-1] += "\n" + group
        else:
            pieces.append(group)
    return [part for piece in pieces for part in _cut(piece, max_chars, rules[1:])]


def _split_block(block: str, max_chars: int) -> list[str]:
    """Cut a block that is too long. Every piece of a code block is a code block again."""
    if len(block) <= max_chars:
        return [block]
    if not is_code(block):
        wrapped = [textwrap.fill(line, max_chars) for line in block.split("\n")]
        return _cut("\n".join(wrapped), max_chars, [_anywhere])
    opening, _, body = block.partition("\n")
    marks = _FENCE.match(opening)
    closing = marks.group(1) if marks else "```"
    body = body.rstrip().removesuffix(closing)
    room = max_chars - len(opening) - len(closing) - 2
    pieces = _cut(body.strip("\n"), room, [_between_statements, _after_empty_line, _anywhere])
    # A single line that is too long is data, such as an image in base64.
    return [
        f"{opening}\n{piece.strip(chr(10))}\n{closing}"
        for piece in pieces
        if piece.strip() and len(piece) <= room
    ]


def _window(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split text between paragraphs into windows of at most ``max_chars``.

    A code block is never cut open. One that is too long becomes several, cut between two
    statements. The last paragraph of a window starts the next one if it is short: it often
    introduces the code that follows.
    """
    blocks = [piece for block in split_blocks(text) for piece in _split_block(block, max_chars)]
    windows: list[str] = []
    current: list[str] = []
    for block in blocks:
        if current and len("\n\n".join([*current, block])) > max_chars:
            windows.append("\n\n".join(current))
            last = current[-1]
            repeat = (
                len(current) > 1
                and not is_code(last)
                and len(last) <= overlap
                and len(last) + 2 + len(block) <= max_chars
            )
            current = [last] if repeat else []
        current.append(block)
    if current:
        windows.append("\n\n".join(current))
    return windows


def chunk_pages(
    pages: list[DocPage], max_chars: int = MAX_CHUNK_CHARS, overlap: int = 150
) -> list[DocChunk]:
    chunks: list[DocChunk] = []
    for page in pages:
        for heading, body in _split_sections(page):
            for text in _window(body, max_chars, overlap):
                if len(text) >= 80:
                    chunks.append(DocChunk(url=page.url, heading=heading, text=text.strip()))
    return chunks
