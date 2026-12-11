from __future__ import annotations

import json
import multiprocessing
import os
import sys
import time
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import click
import pytest
import tiktoken
from click.testing import CliRunner

from contextualize import cli, utils
from contextualize.cache import url as url_cache
from contextualize.cache.sqlite_cache import SqliteLruCache, close_cached_connections
from contextualize.plugins import (
    clear_loaded_plugins_cache,
    get_plugin_entrypoints,
    plugins_loaded,
)
from contextualize.plugins import loader as plugin_loader
from contextualize.references import create_file_references


def _stress_worker(
    db_path_str: str,
    worker_id: int,
    iterations: int,
    max_entries: int,
    max_bytes: int,
    error_queue: multiprocessing.Queue,
) -> None:
    try:
        cache = SqliteLruCache(
            Path(db_path_str),
            max_entries=max_entries,
            max_bytes=max_bytes,
            touch_interval=0.0,
        )
        for i in range(iterations):
            key = f"w{worker_id}-k{i % 45}"
            payload = f"worker={worker_id}:iter={i}:{'x' * 64}".encode("utf-8")
            meta = json.dumps({"w": worker_id, "i": i})
            assert cache.put(key, payload, meta)
            fetched = cache.get(key)
            if fetched is not None:
                assert fetched[0].startswith(f"worker={worker_id}:".encode("utf-8"))
            if i % 11 == 0:
                cache.get(f"w{(worker_id + 1) % 4}-k{i % 20}")
            if i % 19 == 0:
                cache.delete(f"w{worker_id}-k{(i + 7) % 45}")
        close_cached_connections()
    except BaseException as exc:
        error_queue.put(f"worker {worker_id}: {exc!r}")


def _tracking_entrypoint(
    *,
    loads: list[str],
    entrypoint_name: str = "demo",
    plugin_name: str = "demo",
    target_prefix: str = "demo://",
    register_cli_option: bool = False,
    register_root_cmd: str | None = None,
) -> object:
    class _TrackedEntrypoint:
        name = entrypoint_name
        value = f"contextualize_plugins.{entrypoint_name}:plugin"

        def load(self):
            loads.append(entrypoint_name)
            plugin = types.SimpleNamespace()
            plugin.PLUGIN_API_VERSION = "1"
            plugin.PLUGIN_NAME = plugin_name
            plugin.PLUGIN_PRIORITY = 400
            plugin.can_resolve = lambda target, _ctx: target.startswith(target_prefix)
            plugin.resolve = lambda target, _ctx: [
                {
                    "source": target,
                    "label": f"{plugin_name}/item.md",
                    "content": f"resolved:{target}",
                }
            ]
            if register_cli_option:
                def register_cli_options(command_name, command):
                    if command_name != "cat":
                        return
                    command.params.append(
                        click.Option(["--demo-flag"], default=None, help="demo flag")
                    )

                def collect_cli_overrides(command_name, params):
                    if command_name != "cat":
                        return None
                    val = params.get("demo_flag")
                    return {"flag": val} if val else None

                plugin.register_cli_options = register_cli_options
                plugin.collect_cli_overrides = collect_cli_overrides
            if register_root_cmd is not None:
                def register_command(root):
                    @root.command(register_root_cmd)
                    def _plugin_root_cmd() -> None:
                        click.echo(f"ran:{register_root_cmd}")

                plugin.register_command = register_command
            return plugin

    return _TrackedEntrypoint()


def test_local_cat_does_not_load_plugin_entrypoints(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(utils, "TOKEN_CACHE_ROOT", tmp_path / "tok")
    loads: list[str] = []
    ep = _tracking_entrypoint(loads=loads, register_cli_option=True)
    monkeypatch.setattr(plugin_loader, "_iter_plugin_entrypoints", lambda: [ep])
    clear_loaded_plugins_cache()

    note = tmp_path / "sample.txt"
    note.write_text("hello local file\n", encoding="utf-8")

    runner = CliRunner()
    explicit = runner.invoke(cli.cli, ["cat", "--format", "raw", str(note)])
    assert explicit.exit_code == 0
    assert explicit.output == "hello local file\n\n"
    assert loads == []
    assert plugins_loaded() is False

    implicit = runner.invoke(cli.cli, [str(note), "--format", "raw"])
    assert implicit.exit_code == 0
    assert implicit.output == "hello local file\n\n"
    assert loads == []
    assert plugins_loaded() is False

    refs = create_file_references([str(note)], format="raw")
    assert refs["concatenated"] == "hello local file\n"
    assert loads == []
    assert plugins_loaded() is False


def test_plugin_entrypoints_metadata_is_lazy(monkeypatch: pytest.MonkeyPatch) -> None:
    loads: list[str] = []
    ep = _tracking_entrypoint(loads=loads, entrypoint_name="lazy-ep", plugin_name="lazy-ep")
    monkeypatch.setattr(plugin_loader, "_iter_plugin_entrypoints", lambda: [ep])
    clear_loaded_plugins_cache()

    descriptors = get_plugin_entrypoints()
    assert len(descriptors) == 1
    assert descriptors[0].name == "lazy-ep"
    assert loads == []
    assert plugins_loaded() is False


def test_plugin_root_command_and_cli_option_load_on_demand(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(utils, "TOKEN_CACHE_ROOT", tmp_path / "tok")
    loads: list[str] = []
    ep = _tracking_entrypoint(
        loads=loads,
        register_cli_option=True,
        register_root_cmd="myplug",
    )
    monkeypatch.setattr(plugin_loader, "_iter_plugin_entrypoints", lambda: [ep])
    clear_loaded_plugins_cache()

    runner = CliRunner()
    root_res = runner.invoke(cli.cli, ["myplug"])
    assert root_res.exit_code == 0
    assert "ran:myplug" in root_res.output
    assert loads == ["demo"]

    loads.clear()
    clear_loaded_plugins_cache()
    note = tmp_path / "note.txt"
    note.write_text("hi", encoding="utf-8")
    opt_res = runner.invoke(cli.cli, ["cat", str(note), "--format", "raw", "--demo-flag", "v"])
    assert opt_res.exit_code == 0
    assert loads == ["demo"]


def test_non_local_target_loads_plugins_on_demand(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    loads: list[str] = []
    ep = _tracking_entrypoint(loads=loads)
    monkeypatch.setattr(plugin_loader, "_iter_plugin_entrypoints", lambda: [ep])
    clear_loaded_plugins_cache()

    result = create_file_references(["demo://item"], format="raw")
    assert result["concatenated"] == "resolved:demo://item"
    assert loads == ["demo"]


def test_sqlite_lru_cache_enforces_entry_and_byte_bounds(tmp_path: Path) -> None:
    db_path = tmp_path / "lru.sqlite3"
    cache = SqliteLruCache(
        db_path,
        max_entries=3,
        max_bytes=200,
        touch_interval=0.0,
    )
    assert cache.put("k1", b"a" * 40)
    time.sleep(0.005)
    assert cache.put("k2", b"b" * 40)
    time.sleep(0.005)
    assert cache.put("k3", b"c" * 40)
    assert cache.get("k1") is not None
    time.sleep(0.005)
    assert cache.put("k4", b"d" * 40)

    count, total_bytes = cache.stats()
    assert count <= 3
    assert total_bytes <= 200
    assert cache.get("k2") is None
    assert cache.get("k1") is not None
    assert cache.get("k3") is not None
    assert cache.get("k4") is not None

    assert cache.put("oversized", b"z" * 250) is False
    assert cache.get("oversized") is None
    assert cache.integrity_check() == "ok"


def test_sqlite_token_and_url_cache_with_legacy_compat(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tok_root = tmp_path / "tokens"
    monkeypatch.setattr(utils, "TOKEN_CACHE_ROOT", tok_root)
    monkeypatch.delenv("CONTEXTUALIZE_DISABLE_TOKEN_CACHE", raising=False)

    legacy_key = utils._token_cache_key("legacy text", "cl100k_base")
    legacy_path = tok_root / legacy_key[:2] / f"{legacy_key}.json"
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_text(
        json.dumps({"cache_version": 1, "count": 777, "method": "cl100k_base"}),
        encoding="utf-8",
    )
    assert utils.count_tokens("legacy text", target="cl100k_base") == {
        "count": 777,
        "method": "cl100k_base",
    }
    legacy_path.unlink()
    assert utils.count_tokens("legacy text", target="cl100k_base") == {
        "count": 777,
        "method": "cl100k_base",
    }
    assert (tok_root / "token_cache.sqlite3").exists()

    url_root = tmp_path / "urls"
    monkeypatch.setattr(url_cache, "URL_CACHE_ROOT", url_root)
    url_cache.store_cached("https://example.com/a/", "body-a", "text/plain")
    assert url_cache.get_cached("https://example.com/a") == "body-a"
    assert (url_root / "url_cache.sqlite3").exists()
    assert url_cache.get_cached("https://example.com/a", ttl=timedelta(0)) is None

    legacy_url = "https://example.com/legacy"
    legacy_url_key = url_cache.get_cache_key(legacy_url)
    (url_root / f"{legacy_url_key}.content").write_text("legacy-body", encoding="utf-8")
    (url_root / f"{legacy_url_key}.meta.json").write_text(
        json.dumps(
            {
                "url": legacy_url,
                "normalized_url": url_cache.normalize_url(legacy_url),
                "fetched_at": datetime.now(timezone.utc).isoformat(),
                "content_type": "text/plain",
                "size_bytes": 11,
                "cache_version": 1,
            }
        ),
        encoding="utf-8",
    )
    assert url_cache.get_cached(legacy_url) == "legacy-body"
    (url_root / f"{legacy_url_key}.content").unlink()
    assert url_cache.get_cached(legacy_url) == "legacy-body"


def test_sqlite_lru_cache_concurrent_multiprocess_stress(tmp_path: Path) -> None:
    db_path = tmp_path / "stress.sqlite3"
    max_entries = 60
    max_bytes = 24 * 1024
    ctx = multiprocessing.get_context("spawn")
    error_queue = ctx.Queue()
    workers = [
        ctx.Process(
            target=_stress_worker,
            args=(str(db_path), wid, 80, max_entries, max_bytes, error_queue),
        )
        for wid in range(4)
    ]
    for proc in workers:
        proc.start()
    for proc in workers:
        proc.join(timeout=30)
        assert proc.exitcode == 0

    errors = []
    while not error_queue.empty():
        errors.append(error_queue.get())
    assert errors == []

    verifier = SqliteLruCache(
        db_path,
        max_entries=max_entries,
        max_bytes=max_bytes,
    )
    assert verifier.integrity_check() == "ok"
    entry_count, total_bytes = verifier.stats()
    assert 0 < entry_count <= max_entries
    assert 0 < total_bytes <= max_bytes


def test_fast_token_counting_exact_parity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(utils, "TOKEN_CACHE_ROOT", tmp_path / "tok")
    monkeypatch.setenv("CONTEXTUALIZE_DISABLE_TOKEN_CACHE", "1")
    enc = tiktoken.get_encoding("cl100k_base")

    cases = [
        "",
        "hello world",
        "Hello <|endoftext|> world <|fim_prefix|> test <|endofprompt|>",
        "日本語のテキスト 🚀 café naïve\r\nline 2\n   indented\n\n\nend",
        ("def fn(x: int) -> str:\n    return f'{x}'\n\n# comment\n" * 6000),
        ("foo   \n   \nbar.\nbaz123\n<|endoftext|>\nalpha\n" * 6000),
    ]
    for text in cases:
        expected = len(enc.encode(text, disallowed_special=()))
        got = utils.count_tokens(text, target="cl100k_base")
        assert got["count"] == expected
        assert got["method"] == "cl100k_base"
        assert utils.call_tiktoken(text, "cl100k_base")["count"] == expected


def test_ttok_rs_integration_respects_special_tokens_and_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(utils, "TOKEN_CACHE_ROOT", tmp_path / "tok")
    monkeypatch.setenv("CONTEXTUALIZE_DISABLE_TOKEN_CACHE", "1")
    called: list[str] = []

    def _fake_ttok(text: str, encoding_name: str) -> int | None:
        called.append(encoding_name)
        return 42

    monkeypatch.setattr(utils, "_count_tokens_with_ttok_rs", _fake_ttok)
    saved_tiktoken = sys.modules.pop("tiktoken", None)
    try:
        assert utils._count_tiktoken_fast("plain text", "cl100k_base") == {
            "count": 42,
            "method": "cl100k_base",
        }
        assert called == ["cl100k_base"]

        called.clear()
        res_special = utils._count_tiktoken_fast(
            "Hello <|endoftext|> world", "cl100k_base"
        )
        assert called == []
        enc = tiktoken.get_encoding("cl100k_base")
        assert res_special["count"] == len(
            enc.encode("Hello <|endoftext|> world", disallowed_special=())
        )
    finally:
        if saved_tiktoken is not None:
            sys.modules["tiktoken"] = saved_tiktoken
