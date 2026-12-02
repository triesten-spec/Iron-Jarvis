"""Git repo awareness for a project (v1.172.0).

A project's ``root`` may be a git working tree; this surfaces that
READ-ONLY — branch, dirty-file count, ahead/behind vs. its upstream, and
the origin remote — without ever storing any of it on the ``Project`` row,
because git state changes between every read (the user can switch branches
outside Iron Jarvis at any moment) and a cached copy would go stale
immediately.

``repo_info()`` shells out to ``git`` and is a BLOCKING call (process spawn
+ filesystem) — callers reached from the event loop MUST go through
``arepo_info()`` (``asyncio.to_thread``), never call ``repo_info()``
directly from async code (the v1.153.1 "nothing blocking runs on the event
loop" rule — a hung git must never hang a chat/agent turn).

``format_repo_line`` is the ONE formatter every prompt seam calls (agents/
runtime.py, chat_turn.py, routes/chat.py) so the line can never drift
between lanes — same precedent as ``_disclosed_reason`` / ``DRAFT_BLOCK``.
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path
from typing import Any

_TIMEOUT = 2.0  # seconds per git invocation — a hung git must never hang a prompt
_MAX_DIRTY_LINES = 2000  # cap porcelain lines scanned, mirrors _walk_files' bound


def _run(root: str, *args: str) -> str | None:
    """One git invocation; None on ANY failure (missing git, bad root, non-zero
    exit, timeout) — never raises, because an unreadable repo must read as
    'no info' rather than break the caller."""
    try:
        proc = subprocess.run(
            ["git", "-C", root, *args],
            capture_output=True,
            text=True,
            timeout=_TIMEOUT,
        )
    except Exception:  # noqa: BLE001
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def repo_info(root: str) -> dict[str, Any] | None:
    """Best-effort git status for *root*. Returns None when *root* isn't
    inside a git working tree (or git isn't installed) — that is reported as
    "not a repo", never as an error. BLOCKING — see module docstring."""
    root = (root or "").strip()
    if not root or not Path(root).is_dir() or shutil.which("git") is None:
        return None
    toplevel = _run(root, "rev-parse", "--show-toplevel")
    if not toplevel:
        return None

    branch = _run(root, "branch", "--show-current") or ""
    detached = not branch
    if detached:
        short = _run(root, "rev-parse", "--short", "HEAD") or "?"
        branch = f"HEAD@{short}"

    porcelain = _run(root, "status", "--porcelain") or ""
    dirty_lines = [ln for ln in porcelain.splitlines()[:_MAX_DIRTY_LINES] if ln.strip()]
    dirty_count = len(dirty_lines)

    ahead: int | None = None
    behind: int | None = None
    upstream = _run(
        root, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}"
    )
    if upstream:
        counts = _run(root, "rev-list", "--left-right", "--count", f"HEAD...{upstream}")
        parts = (counts or "").split()
        if len(parts) == 2 and all(p.isdigit() for p in parts):
            ahead, behind = int(parts[0]), int(parts[1])

    remote = _run(root, "remote", "get-url", "origin")
    head_message = (_run(root, "log", "-1", "--format=%s") or "")[:120]

    return {
        "is_repo": True,
        "root": toplevel,
        "branch": branch,
        "detached": detached,
        "dirty": dirty_count > 0,
        "dirty_count": dirty_count,
        "ahead": ahead,
        "behind": behind,
        "upstream": upstream,
        "remote": remote,
        "head_message": head_message,
    }


async def arepo_info(root: str) -> dict[str, Any] | None:
    """Async wrapper — the only way code running on the event loop may reach
    ``repo_info``. Bounded + exception-swallowing: a prompt turn must never
    fail because git is slow, missing, or the folder moved."""
    try:
        return await asyncio.to_thread(repo_info, root)
    except Exception:  # noqa: BLE001
        return None


def format_repo_line(info: dict[str, Any] | None) -> str:
    """Render *info* (from repo_info/arepo_info) as the single line every
    prompt seam injects. Empty string when there's nothing to show (not a
    repo, or info is None) — callers skip appending an empty line."""
    if not info or not info.get("is_repo"):
        return ""
    bits = [f"branch {info.get('branch') or '?'}"]
    if info.get("dirty"):
        bits.append(f"{info.get('dirty_count', 0)} uncommitted change(s)")
    else:
        bits.append("clean")
    ahead, behind = info.get("ahead"), info.get("behind")
    if ahead is not None and behind is not None and (ahead or behind):
        bits.append(f"{ahead} ahead/{behind} behind {info.get('upstream') or 'upstream'}")
    return "Git repo: " + ", ".join(bits)
