# -*- coding: utf-8 -*-
"""Extraction of Python code blocks from markdown-style fenced blocks."""

import re
from typing import List, Optional, Tuple

# Info strings (fence tags) that mark a fenced block as Python. An empty tag
# (a bare ``` fence) is treated as Python to match the previous behavior of
# the code graders.
PYTHON_FENCE_TAGS = frozenset({"", "python", "py", "python3"})

# Matches any fenced block and captures its info string (tag) so that every
# fence is consumed in document order. The previous pattern used by the code
# graders, r"```(?:python)?\s*\n(.*?)\n\s*```", only matched bare or
# lowercase-```python fences; any other fence (```Python, ```py, ```js, ...)
# was skipped by the matcher, so its closing fence could pair with the next
# recognized opening fence and the prose in between was captured as a "code
# block".
# The closing fence of an empty block follows the opening fence's newline
# directly, so the newline between content and the closing fence must be
# optional; otherwise an empty fence (```js\n```) is not consumed at all and
# its opening marker can pair with a later fence, leaving the block after it
# unchecked (review follow-up on #209).
# The closing fence must sit on its own line: it is either preceded by a
# newline (with optional indentation) or, for an empty block, sits at the
# start of the line following the opening fence. A fence marker embedded
# mid-line — inside a Python comment or string literal such as
# s = "```" — must NOT close the block, or everything after it would be
# silently dropped from extraction (second review follow-up on #209).
# The last group is the closing fence's indentation (see _find_fenced_blocks).
_FENCED_BLOCK_PATTERN = re.compile(r"```([^\n`]*)\s*\n(.*?)(?:\n\s*)?^([ \t]*)```", re.DOTALL | re.MULTILINE)


def _find_fenced_blocks(text: str) -> List[Tuple[str, str]]:
    """Find the fenced blocks in ``text``.

    A block inside a list item is indented as a whole, and that indentation is
    not part of its code. It is read from the closing fence, because the opening
    one can follow the list marker (``1. ```python``). Code with a line indented
    less than the closing fence is returned as written.

    Args:
        text: Response text that may contain markdown-style fenced blocks.

    Returns:
        List of (tag, content) tuples in document order.
    """
    blocks = []
    for tag, content, indent in _FENCED_BLOCK_PATTERN.findall(text):
        if all(line.startswith(indent) for line in content.split("\n") if line.strip()):
            content = re.sub(f"^{indent}", "", content, flags=re.MULTILINE)
        blocks.append((tag, content))
    return blocks


def extract_python_code_blocks(text: str) -> Tuple[List[str], int]:
    """Extract the contents of Python fenced code blocks from ``text``.

    Args:
        text: Response text that may contain markdown-style fenced blocks.

    Returns:
        Tuple of (python_blocks, skipped_block_count). ``python_blocks`` holds
        the content of every fence tagged as Python (case-insensitive
        ``python``/``py``/``python3``, or untagged), in document order.
        ``skipped_block_count`` is the number of fenced blocks carrying other
        tags (e.g. ```js), which are ignored.

    Example:
        >>> blocks, skipped = extract_python_code_blocks(
        ...     "```js\\nx\\n```\\nsome prose\\n```python\\nprint(1)\\n```"
        ... )
        >>> blocks, skipped
        (['print(1)'], 1)
    """
    fenced = _find_fenced_blocks(text)
    python_blocks = [content for tag, content in fenced if tag.strip().lower() in PYTHON_FENCE_TAGS]
    return python_blocks, len(fenced) - len(python_blocks)


def extract_first_python_code(text: str) -> Optional[str]:
    """Return the code of the first Python fenced block in ``text``.

    Explicitly tagged fences (``python``/``py``/``python3``, case-insensitive)
    take precedence over untagged `` ``` `` fences, so a response containing
    both a plain fence and a `` ```python `` fence yields the tagged block —
    the precedence ``CodeExecutionGrader`` historically used. This also makes
    extraction CRLF-safe: a `` ```python\\r\\n `` fence still matches, while
    hand-rolled `` ```python\\n `` patterns silently fall back to the whole
    response (markers included) and fail to execute.

    Args:
        text: Response text that may contain markdown-style fenced blocks.

    Returns:
        The code of the first explicitly tagged Python block, else the first
        untagged block, or ``None`` when no Python/untagged fence exists.

    Example:
        >>> extract_first_python_code("```\nplain\n```\n```python\nprint(1)\n```")
        'print(1)'
    """
    fenced = _find_fenced_blocks(text)
    tagged = [content for tag, content in fenced if tag.strip() and tag.strip().lower() in PYTHON_FENCE_TAGS]
    if tagged:
        return tagged[0]
    untagged = [content for tag, content in fenced if not tag.strip()]
    if untagged:
        return untagged[0]
    return None
