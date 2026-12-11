from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import lru_cache
from types import ModuleType
from typing import Any

from .api import (
    PLUGIN_API_VERSION,
    PLUGIN_ENTRYPOINT_GROUP,
    LoadedPlugin,
    TranscriptionGate,
    TranscriptionProvider,
)


@dataclass(frozen=True)
class _PluginCandidate:
    plugin: LoadedPlugin


@dataclass(frozen=True)
class PluginEntrypointInfo:
    name: str
    value: str
    origin: str
    entrypoint: Any


_CACHE_GENERATION = 0
_LOADED_BY_ORIGIN: dict[str, _PluginCandidate | None] = {}


def _warn(message: str) -> None:
    print(f"Warning: {message}", file=sys.stderr, flush=True)


def _as_name(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def _noop_can_resolve(_target: Any, _context: Any) -> bool:
    return False


def _noop_resolve(_target: Any, _context: Any) -> list:
    return []


def _validate_plugin_callables(
    *,
    name: str,
    origin: str,
    can_resolve: Any,
    resolve: Any,
    register_auth_command: Any,
    list_targets: Any,
    materialize: Any,
    classify_target: Any,
    normalize_manifest_config: Any,
    register_cli_options: Any,
    collect_cli_overrides: Any,
    probe_freshness: Any,
    register_command: Any,
    transcription_providers: Any,
    transcription_gates: Any,
    plugin_kind: Any,
    priority: int,
    revision: str | None,
) -> LoadedPlugin | None:
    if can_resolve is None and resolve is None:
        can_resolve = _noop_can_resolve
        resolve = _noop_resolve
    if not callable(can_resolve):
        _warn(f"plugin '{name}' has non-callable can_resolve ({origin})")
        return None
    if not callable(resolve):
        _warn(f"plugin '{name}' has non-callable resolve ({origin})")
        return None
    list_targets_hook = None
    if list_targets is not None:
        if not callable(list_targets):
            _warn(f"plugin '{name}' has non-callable list_targets ({origin})")
            return None
        list_targets_hook = list_targets
    materialize_hook = None
    if materialize is not None:
        if not callable(materialize):
            _warn(f"plugin '{name}' has non-callable materialize ({origin})")
            return None
        materialize_hook = materialize
    auth_hook = None
    if register_auth_command is not None:
        if not callable(register_auth_command):
            _warn(f"plugin '{name}' has non-callable register_auth_command ({origin})")
            return None
        auth_hook = register_auth_command
    classify_hook = None
    if classify_target is not None:
        if not callable(classify_target):
            _warn(f"plugin '{name}' has non-callable classify_target ({origin})")
            return None
        classify_hook = classify_target
    normalize_hook = None
    if normalize_manifest_config is not None:
        if not callable(normalize_manifest_config):
            _warn(
                f"plugin '{name}' has non-callable normalize_manifest_config ({origin})"
            )
            return None
        normalize_hook = normalize_manifest_config
    cli_register_hook = None
    if register_cli_options is not None:
        if not callable(register_cli_options):
            _warn(f"plugin '{name}' has non-callable register_cli_options ({origin})")
            return None
        cli_register_hook = register_cli_options
    cli_collect_hook = None
    if collect_cli_overrides is not None:
        if not callable(collect_cli_overrides):
            _warn(f"plugin '{name}' has non-callable collect_cli_overrides ({origin})")
            return None
        cli_collect_hook = collect_cli_overrides
    freshness_hook = None
    if probe_freshness is not None:
        if not callable(probe_freshness):
            _warn(f"plugin '{name}' has non-callable probe_freshness ({origin})")
            return None
        freshness_hook = probe_freshness
    register_command_hook = None
    if register_command is not None:
        if not callable(register_command):
            _warn(f"plugin '{name}' has non-callable register_command ({origin})")
            return None
        register_command_hook = register_command
    provider_items: tuple[TranscriptionProvider, ...] = ()
    if transcription_providers is not None:
        if not isinstance(transcription_providers, (list, tuple)):
            _warn(
                f"plugin '{name}' returned invalid transcription providers ({origin})"
            )
            return None
        normalized_items: list[TranscriptionProvider] = []
        for item in transcription_providers:
            if not isinstance(item, TranscriptionProvider):
                _warn(
                    f"plugin '{name}' returned non-provider transcription hook ({origin})"
                )
                return None
            normalized_items.append(item)
        provider_items = tuple(normalized_items)
    gate_items: tuple[TranscriptionGate, ...] = ()
    if transcription_gates is not None:
        if not isinstance(transcription_gates, (list, tuple)):
            _warn(f"plugin '{name}' returned invalid transcription gates ({origin})")
            return None
        normalized_gates: list[TranscriptionGate] = []
        for item in transcription_gates:
            if not isinstance(item, TranscriptionGate):
                _warn(
                    f"plugin '{name}' returned non-gate transcription hook ({origin})"
                )
                return None
            normalized_gates.append(item)
        gate_items = tuple(normalized_gates)
    normalized_kind = "source"
    if plugin_kind is not None:
        if not isinstance(plugin_kind, str):
            _warn(f"plugin '{name}' has invalid plugin_kind ({origin})")
            return None
        candidate_kind = plugin_kind.strip().lower()
        if candidate_kind not in {"source", "processor"}:
            _warn(
                f"plugin '{name}' has unsupported plugin_kind={plugin_kind!r} ({origin})"
            )
            return None
        normalized_kind = candidate_kind
    return LoadedPlugin(
        name=name,
        priority=priority,
        origin=origin,
        can_resolve=can_resolve,
        resolve=resolve,
        revision=revision,
        list_targets=list_targets_hook,
        materialize=materialize_hook,
        register_auth_command=auth_hook,
        classify_target=classify_hook,
        normalize_manifest_config=normalize_hook,
        register_cli_options=cli_register_hook,
        collect_cli_overrides=cli_collect_hook,
        probe_freshness=freshness_hook,
        register_command=register_command_hook,
        transcription_providers=provider_items,
        transcription_gates=gate_items,
        plugin_kind=normalized_kind,
    )


def _iter_plugin_entrypoints() -> list[Any]:
    try:
        from importlib import metadata as importlib_metadata

        loaded = importlib_metadata.entry_points()
    except Exception:
        return []

    try:
        selected = loaded.select(group=PLUGIN_ENTRYPOINT_GROUP)
        return list(selected)
    except Exception:
        by_group = getattr(loaded, "get", None)
        if callable(by_group):
            try:
                return list(by_group(PLUGIN_ENTRYPOINT_GROUP, []))
            except Exception:
                return []
    return []


@lru_cache(maxsize=1)
def get_plugin_entrypoints() -> tuple[PluginEntrypointInfo, ...]:
    descriptors: list[PluginEntrypointInfo] = []
    for entrypoint in _iter_plugin_entrypoints():
        ep_name = _as_name(getattr(entrypoint, "name", None)) or "unknown"
        ep_value = _as_name(getattr(entrypoint, "value", None)) or ep_name
        descriptors.append(
            PluginEntrypointInfo(
                name=ep_name,
                value=ep_value,
                origin=f"entrypoint:{ep_value}",
                entrypoint=entrypoint,
            )
        )
    return tuple(descriptors)


def _load_single_entrypoint(
    descriptor: PluginEntrypointInfo,
) -> _PluginCandidate | None:
    if descriptor.origin in _LOADED_BY_ORIGIN:
        return _LOADED_BY_ORIGIN[descriptor.origin]

    ep_name = descriptor.name
    ep_value = descriptor.value
    origin = descriptor.origin
    entrypoint = descriptor.entrypoint
    try:
        exported = entrypoint.load()
    except Exception as exc:
        _warn(f"entrypoint plugin '{ep_name}' failed to load: {exc}")
        _LOADED_BY_ORIGIN[origin] = None
        return None

    module = exported if isinstance(exported, ModuleType) else None
    plugin_obj = module if module is not None else exported

    name = _as_name(getattr(plugin_obj, "PLUGIN_NAME", None)) or ep_name
    api_version = _as_name(getattr(plugin_obj, "PLUGIN_API_VERSION", None))
    if api_version and api_version != PLUGIN_API_VERSION:
        _warn(
            f"entrypoint plugin '{name}' api_version={api_version!r} is unsupported"
        )
        _LOADED_BY_ORIGIN[origin] = None
        return None

    priority = 0
    try:
        priority = int(getattr(plugin_obj, "PLUGIN_PRIORITY", 0))
    except Exception:
        priority = 0
    distribution = getattr(entrypoint, "dist", None)
    distribution_version = _as_name(getattr(distribution, "version", None))
    revision = (
        f"{ep_value}@{distribution_version}" if distribution_version else ep_value
    )

    transcription_providers = None
    get_providers = getattr(plugin_obj, "get_transcription_providers", None)
    if callable(get_providers):
        try:
            transcription_providers = get_providers()
        except Exception as exc:
            _warn(
                f"entrypoint plugin '{name}' transcription provider discovery failed: {exc}"
            )
            _LOADED_BY_ORIGIN[origin] = None
            return None
    transcription_gates = None
    get_gates = getattr(plugin_obj, "get_transcription_gates", None)
    if callable(get_gates):
        try:
            transcription_gates = get_gates()
        except Exception as exc:
            _warn(
                f"entrypoint plugin '{name}' transcription gate discovery failed: {exc}"
            )
            _LOADED_BY_ORIGIN[origin] = None
            return None

    loaded = _validate_plugin_callables(
        name=name,
        origin=origin,
        can_resolve=getattr(plugin_obj, "can_resolve", None),
        resolve=getattr(plugin_obj, "resolve", None),
        list_targets=getattr(plugin_obj, "list_targets", None),
        materialize=getattr(plugin_obj, "materialize", None),
        register_auth_command=getattr(plugin_obj, "register_auth_command", None),
        classify_target=getattr(plugin_obj, "classify_target", None),
        normalize_manifest_config=getattr(
            plugin_obj, "normalize_manifest_config", None
        ),
        register_cli_options=getattr(plugin_obj, "register_cli_options", None),
        collect_cli_overrides=getattr(plugin_obj, "collect_cli_overrides", None),
        probe_freshness=getattr(plugin_obj, "probe_freshness", None),
        register_command=getattr(plugin_obj, "register_command", None),
        transcription_providers=transcription_providers,
        transcription_gates=transcription_gates,
        plugin_kind=getattr(plugin_obj, "PLUGIN_KIND", None),
        priority=priority,
        revision=revision,
    )
    candidate = _PluginCandidate(plugin=loaded) if loaded is not None else None
    _LOADED_BY_ORIGIN[origin] = candidate
    return candidate


def _load_entrypoint_plugins() -> list[_PluginCandidate]:
    plugins: list[_PluginCandidate] = []
    for descriptor in get_plugin_entrypoints():
        candidate = _load_single_entrypoint(descriptor)
        if candidate is not None:
            plugins.append(candidate)
    return plugins


def _choose_candidate(
    current: _PluginCandidate,
    candidate: _PluginCandidate,
) -> _PluginCandidate:
    if candidate.plugin.priority > current.plugin.priority:
        return candidate
    if candidate.plugin.priority < current.plugin.priority:
        return current
    if candidate.plugin.origin < current.plugin.origin:
        return candidate
    return current


def _dedupe_candidates(candidates: list[_PluginCandidate]) -> list[_PluginCandidate]:
    selected: dict[str, _PluginCandidate] = {}
    for candidate in candidates:
        name = candidate.plugin.name
        existing = selected.get(name)
        if existing is None:
            selected[name] = candidate
            continue
        chosen = _choose_candidate(existing, candidate)
        if chosen is existing:
            _warn(
                f"plugin '{name}' from {candidate.plugin.origin} ignored; using {existing.plugin.origin}"
            )
        else:
            _warn(
                f"plugin '{name}' from {existing.plugin.origin} replaced by {candidate.plugin.origin}"
            )
            selected[name] = chosen
    return list(selected.values())


@lru_cache(maxsize=1)
def get_loaded_plugins() -> tuple[LoadedPlugin, ...]:
    candidates = _load_entrypoint_plugins()
    deduped = _dedupe_candidates(candidates)
    loaded = [candidate.plugin for candidate in deduped]
    loaded.sort(key=lambda plugin: (-plugin.priority, plugin.name, plugin.origin))
    return tuple(loaded)


def plugin_cache_generation() -> int:
    return _CACHE_GENERATION


def plugins_loaded() -> bool:
    return get_loaded_plugins.cache_info().currsize > 0


def clear_loaded_plugins_cache() -> None:
    global _CACHE_GENERATION
    _CACHE_GENERATION += 1
    _LOADED_BY_ORIGIN.clear()
    get_plugin_entrypoints.cache_clear()
    get_loaded_plugins.cache_clear()
