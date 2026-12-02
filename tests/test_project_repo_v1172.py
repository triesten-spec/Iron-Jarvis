"""Git repo awareness for a project (v1.172.0): repo_info/arepo_info/
format_repo_line, the /projects/{id}/repo endpoint, and the git line
reaching every prompt seam (chat, chat/stream, agent session) the same
way the project folder line already does.

Offline: drives the real ``git`` binary in ``tmp_path``; no network/provider.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from iron_jarvis.daemon.app import create_app
from iron_jarvis.projects.repo_info import arepo_info, format_repo_line, repo_info


def _git(args, cwd):
    proc = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout
    return proc.stdout


def _make_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    _git(["init", "-b", "main"], path)
    _git(["config", "user.email", "t@t"], path)
    _git(["config", "user.name", "t"], path)
    (path / "a.txt").write_text("one\n")
    _git(["add", "-A"], path)
    _git(["commit", "-m", "base"], path)
    return path


def _client(tmp_path):
    return TestClient(create_app(str(tmp_path)))


# --------------------------------------------------------------------------- #
# repo_info() / format_repo_line() — pure unit tests
# --------------------------------------------------------------------------- #
def test_not_a_repo_returns_none(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    assert repo_info(str(plain)) is None
    assert format_repo_line(None) == ""


def test_empty_or_missing_root_returns_none(tmp_path):
    assert repo_info("") is None
    assert repo_info(str(tmp_path / "does-not-exist")) is None


def test_clean_repo_reports_branch_and_clean(tmp_path):
    repo = _make_repo(tmp_path / "repo")
    info = repo_info(str(repo))
    assert info is not None
    assert info["is_repo"] is True
    assert info["branch"] == "main"
    assert info["detached"] is False
    assert info["dirty"] is False
    assert info["dirty_count"] == 0
    assert format_repo_line(info) == "Git repo: branch main, clean"


def test_dirty_repo_counts_changes(tmp_path):
    repo = _make_repo(tmp_path / "repo")
    (repo / "a.txt").write_text("two\n")
    (repo / "b.txt").write_text("new\n")
    info = repo_info(str(repo))
    assert info["dirty"] is True
    assert info["dirty_count"] == 2
    assert format_repo_line(info) == "Git repo: branch main, 2 uncommitted change(s)"


def test_detached_head_reports_short_sha(tmp_path):
    repo = _make_repo(tmp_path / "repo")
    sha = _git(["rev-parse", "HEAD"], repo).strip()
    _git(["checkout", sha], repo)
    info = repo_info(str(repo))
    assert info["detached"] is True
    assert info["branch"].startswith("HEAD@")


def test_ahead_behind_against_upstream(tmp_path):
    bare = tmp_path / "origin.git"
    _git(["init", "--bare", "-b", "main", str(bare)], tmp_path)
    repo = _make_repo(tmp_path / "repo")
    _git(["remote", "add", "origin", str(bare)], repo)
    _git(["push", "-u", "origin", "main"], repo)

    (repo / "a.txt").write_text("three\n")
    _git(["add", "-A"], repo)
    _git(["commit", "-m", "ahead"], repo)

    info = repo_info(str(repo))
    assert info["ahead"] == 1
    assert info["behind"] == 0
    assert info["remote"] == str(bare)
    assert "1 ahead/0 behind" in format_repo_line(info)


@pytest.mark.asyncio
async def test_arepo_info_matches_sync(tmp_path):
    repo = _make_repo(tmp_path / "repo")
    assert await arepo_info(str(repo)) == repo_info(str(repo))


@pytest.mark.asyncio
async def test_arepo_info_never_raises_on_bogus_root():
    assert await arepo_info("/definitely/not/a/real/path") is None


# --------------------------------------------------------------------------- #
# GET /projects/{id}/repo
# --------------------------------------------------------------------------- #
def test_repo_endpoint_no_root_is_not_a_repo(tmp_path):
    client = _client(tmp_path)
    pid = client.post("/projects", json={"name": "No Folder"}).json()["id"]
    assert client.get(f"/projects/{pid}/repo").json() == {"is_repo": False}


def test_repo_endpoint_folder_not_a_repo(tmp_path):
    client = _client(tmp_path)
    plain = tmp_path / "plain-folder"
    plain.mkdir()
    pid = client.post("/projects", json={"name": "Plain", "root": str(plain)}).json()["id"]
    assert client.get(f"/projects/{pid}/repo").json() == {"is_repo": False}


def test_repo_endpoint_real_repo(tmp_path):
    client = _client(tmp_path)
    repo = _make_repo(tmp_path / "work" / "repo")
    pid = client.post("/projects", json={"name": "Repo", "root": str(repo)}).json()["id"]
    r = client.get(f"/projects/{pid}/repo").json()
    assert r["is_repo"] is True
    assert r["branch"] == "main"
    assert r["dirty"] is False


def test_repo_endpoint_404_unknown_project(tmp_path):
    client = _client(tmp_path)
    assert client.get("/projects/nope/repo").status_code == 404


# --------------------------------------------------------------------------- #
# The git line reaches every prompt seam — same bug class as v1.144.0
# ("chat has it, agents don't"), proven here for this new injection.
# --------------------------------------------------------------------------- #
def test_git_line_reaches_every_prompt_seam(tmp_path, monkeypatch):
    client = _client(tmp_path)
    repo = _make_repo(tmp_path / "work" / "repo")
    (repo / "dirty.txt").write_text("uncommitted\n")  # 1 dirty file, deterministic
    pid = client.post(
        "/projects", json={"name": "Spine Repo", "root": str(repo)}
    ).json()["id"]

    platform = client.app.state.platform
    seen: dict = {}
    real_get = platform.providers.get

    def spy_get(p, m=None):
        adapter = real_get(p, m)
        real_complete = adapter.complete
        real_stream = adapter.stream

        async def spy_complete(*, system, messages, tools):
            seen["complete"] = system
            return await real_complete(system=system, messages=messages, tools=tools)

        async def spy_stream(*, system, messages, tools):
            seen["stream"] = system
            async for frame in real_stream(system=system, messages=messages, tools=tools):
                yield frame

        adapter.complete = spy_complete
        adapter.stream = spy_stream
        return adapter

    monkeypatch.setattr(platform.providers, "get", spy_get)

    expected = "Git repo: branch main, 1 uncommitted change(s)"

    # (a) Agent session — agents/runtime.py's _project_context.
    assert client.post(
        "/sessions", json={"task": "do x", "wait": True, "project_id": pid}
    ).status_code == 200
    assert expected in seen["complete"], "agent-runtime seam"

    # (b) POST /chat — chat_turn.py's inline copy.
    seen.pop("complete", None)
    assert client.post(
        "/chat",
        json={"messages": [{"role": "user", "content": "hi"}], "project_id": pid},
    ).status_code == 200
    assert expected in seen["complete"], "chat seam"

    # (c) POST /chat/stream — routes/chat.py's lock-step inline copy.
    assert client.post(
        "/chat/stream",
        json={"messages": [{"role": "user", "content": "hi"}], "project_id": pid},
    ).status_code == 200
    assert expected in seen["stream"], "chat stream seam"


def test_no_git_line_when_project_has_no_repo(tmp_path, monkeypatch):
    """A project with a plain (non-git) folder gets the folder line but no
    'Git repo:' line — the injection must be silent, not fabricate a repo."""
    client = _client(tmp_path)
    plain = tmp_path / "plain-folder"
    plain.mkdir()
    pid = client.post(
        "/projects", json={"name": "Plain Project", "root": str(plain)}
    ).json()["id"]

    platform = client.app.state.platform
    seen: dict = {}
    real_get = platform.providers.get

    def spy_get(p, m=None):
        adapter = real_get(p, m)
        real_complete = adapter.complete

        async def spy(*, system, messages, tools):
            seen["system"] = system
            return await real_complete(system=system, messages=messages, tools=tools)

        adapter.complete = spy
        return adapter

    monkeypatch.setattr(platform.providers, "get", spy_get)
    client.post("/sessions", json={"task": "do x", "wait": True, "project_id": pid})
    assert "Project folder:" in seen["system"]
    assert "Git repo:" not in seen["system"]
