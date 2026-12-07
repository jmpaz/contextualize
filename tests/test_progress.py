from __future__ import annotations

import re

from contextualize.progress import (
    set_live_progress,
    progress_events,
    progress_summary_lines,
    record_progress,
    reset_progress,
    reset_progress_context,
    log_progress,
    set_progress_context,
    write_progress_log,
)
from contextualize.runtime import (
    get_payload_media_jobs,
    get_payload_spec_jobs,
    reset_payload_media_jobs,
    reset_payload_spec_jobs,
    reset_verbose_logging,
    set_payload_media_jobs,
    set_payload_spec_jobs,
    set_verbose_logging,
)


_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def _strip_ansi(value: str) -> str:
    return _ANSI_RE.sub("", value)


def test_progress_summary_groups_by_context_provider_operation() -> None:
    reset_progress()
    token = set_progress_context("gamedev")
    try:
        record_progress("arena", "channel", "cache_hit")
        record_progress("arena", "channel", "cache_hit")
        record_progress("arena", "media", "processed")
    finally:
        reset_progress_context(token)

    lines = progress_summary_lines()

    assert "Progress summary:" in lines
    assert "  context gamedev:" in lines
    assert "    arena channel: cache_hit=2" in lines
    assert "    arena media: processed=1" in lines
    reset_progress()


def test_progress_summary_includes_failure_reason() -> None:
    reset_progress()
    token = set_progress_context("loom-rs")
    try:
        log_progress(
            "hydrate",
            "linked-manifest",
            "failed",
            target="/home/josh/notes/qvao.md",
            detail="Component 'general' path not found: /home/josh/sandbox/resume/resume.tex",
        )
    finally:
        reset_progress_context(token)

    lines = progress_summary_lines()

    assert any("linked-manifest: failed=1" in line for line in lines)
    assert any("latest_failure=/home/josh/notes/qvao.md" in line for line in lines)
    assert any("resume.tex" in line for line in lines)
    reset_progress()


def test_payload_job_overrides_take_precedence_over_env(monkeypatch) -> None:
    monkeypatch.setenv("CONTEXTUALIZE_PAYLOAD_SPEC_JOBS", "3")
    monkeypatch.setenv("CONTEXTUALIZE_PAYLOAD_MEDIA_JOBS", "2")
    spec_token = set_payload_spec_jobs(9)
    media_token = set_payload_media_jobs(6)
    try:
        assert get_payload_spec_jobs() == 9
        assert get_payload_media_jobs() == 6
    finally:
        reset_payload_spec_jobs(spec_token)
        reset_payload_media_jobs(media_token)

    assert get_payload_spec_jobs() == 3
    assert get_payload_media_jobs() == 2


def test_live_progress_uses_rich_task_rows(capsys) -> None:
    reset_progress()
    token = set_verbose_logging(True)
    try:
        set_live_progress(True, force_terminal=True, transient=False)
        log_progress("hydrate", "component", "total", count=2)
        log_progress("hydrate", "component", "start", target="arena")
        log_progress("arena", "channel", "cache_hit", target="Cached Channel")
        log_progress(
            "plugins",
            "embedded-list",
            "start",
            detail="targets=3 jobs=2",
        )
        log_progress("plugins", "embedded-list", "done", detail="targets")
        write_progress_log("[audio-transcription] request start")
        log_progress("hydrate", "component", "done", target="arena")
    finally:
        set_live_progress(False)
        reset_verbose_logging(token)

    captured = _strip_ansi(capsys.readouterr().err)
    assert "[progress]" not in captured
    assert "progress:" not in captured
    assert "components" in captured
    assert "arena channel" in captured
    assert "plugins embedded list" in captured
    assert "3/3" in captured
    assert "[audio-transcription] request start" in captured
    assert "hit=1" in captured
    assert "  hydrate component: total=2 done=1" in progress_summary_lines()
    assert "  arena channel: cache_hit=1" in progress_summary_lines()
    reset_progress()


def test_live_progress_resets_embedded_target_counts(capsys) -> None:
    reset_progress()
    token = set_verbose_logging(True)
    try:
        set_live_progress(True, force_terminal=True, transient=False)
        log_progress(
            "plugins",
            "embedded-resolve",
            "start",
            detail="targets=1 jobs=2",
        )
        log_progress("plugins", "embedded-resolve", "processed", target="demo://a")
        log_progress("plugins", "embedded-resolve", "done", detail="targets")
        log_progress(
            "plugins",
            "embedded-resolve",
            "start",
            detail="targets=3 jobs=2",
        )
        log_progress("plugins", "embedded-resolve", "processed", target="demo://b")
    finally:
        set_live_progress(False)
        reset_verbose_logging(token)

    captured = _strip_ansi(capsys.readouterr().err)
    assert "1/3" in captured
    assert "0/3 done=1" not in captured
    reset_progress()


def test_progress_journal_appends_jsonl_when_configured(tmp_path, monkeypatch) -> None:
    import json

    from contextualize import progress as progress_module

    journal = tmp_path / "nested" / "progress.jsonl"
    monkeypatch.setenv("CONTEXTUALIZE_PROGRESS_JOURNAL", str(journal))
    monkeypatch.setattr(progress_module, "_JOURNAL_HANDLE", None)
    monkeypatch.setattr(progress_module, "_JOURNAL_FAILED", False)

    reset_progress()
    token = set_progress_context("demo")
    try:
        record_progress("arena", "channel", "cache_miss", target="computing", count=412)
    finally:
        reset_progress_context(token)
        progress_module._JOURNAL_HANDLE = None

    lines = [line for line in journal.read_text().splitlines() if line.strip()]
    assert len(lines) == 1
    event = json.loads(lines[0])
    assert event["provider"] == "arena"
    assert event["operation"] == "channel"
    assert event["outcome"] == "cache_miss"
    assert event["target"] == "computing"
    assert event["count"] == 412
    assert event["context"] == "demo"
    assert event["timestamp"]


def test_progress_journal_is_off_by_default(tmp_path, monkeypatch) -> None:
    from contextualize import progress as progress_module

    monkeypatch.delenv("CONTEXTUALIZE_PROGRESS_JOURNAL", raising=False)
    monkeypatch.setattr(progress_module, "_JOURNAL_HANDLE", None)
    monkeypatch.setattr(progress_module, "_JOURNAL_FAILED", False)

    reset_progress()
    record_progress("arena", "channel", "cache_miss")

    assert list(tmp_path.iterdir()) == []


def test_progress_events_returns_a_copy_filtered_by_context() -> None:
    reset_progress()
    token = set_progress_context("one-call")
    try:
        record_progress("codex-app-server", "image-description", "processed", count=42)
    finally:
        reset_progress_context(token)
    record_progress("markitdown", "image-cache", "cache_hit")

    scoped = progress_events("one-call")

    assert [(event.provider, event.count) for event in scoped] == [
        ("codex-app-server", 42)
    ]
    assert len(progress_events()) == 2
    scoped.clear()
    assert len(progress_events("one-call")) == 1
    reset_progress()


def test_clear_progress_context_and_event_bound(monkeypatch) -> None:
    from contextualize import progress as progress_module

    reset_progress()
    monkeypatch.setattr(progress_module, "_MAX_EVENTS", 5)

    t1 = set_progress_context("req-1")
    try:
        for i in range(4):
            record_progress("arena", "block", "cache_hit", count=i)
    finally:
        reset_progress_context(t1)

    t2 = set_progress_context("req-2")
    try:
        for i in range(3):
            record_progress("arena", "block", "cache_hit", count=i)
    finally:
        reset_progress_context(t2)

    assert len(progress_events()) == 5
    removed = progress_module.clear_progress_context("req-1")
    assert removed == 2
    assert progress_events("req-1") == []
    assert len(progress_events("req-2")) == 3
    reset_progress()
