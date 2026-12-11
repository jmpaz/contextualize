from __future__ import annotations

from typing import Any

import click

from .loader import (
    get_loaded_plugins,
    plugin_cache_generation,
    plugins_loaded,
)

_SYNCED_PLUGINS_ATTR = "_contextualize_synced_cli_plugins"
_SYNCED_GENERATION_ATTR = "_contextualize_synced_cli_generation"
_ROOT_COMMANDS_ATTR = "_contextualize_root_command_plugins"
_ROOT_GENERATION_ATTR = "_contextualize_root_command_generation"
_PLUGIN_ROOT_NAMES_ATTR = "_contextualize_plugin_root_names"


def _warn(message: str) -> None:
    click.echo(f"Warning: {message}", err=True)


def sync_plugin_cli_commands(root: click.Group) -> None:
    generation = plugin_cache_generation()
    commands = [
        ("cat", root.commands.get("cat")),
        ("hydrate", root.commands.get("hydrate")),
        ("payload", root.commands.get("payload")),
    ]
    contexts = root.commands.get("contexts")
    if isinstance(contexts, click.Group):
        commands.append(("hydrate", contexts.commands.get("hydrate")))

    pending = [
        (command_name, command)
        for command_name, command in commands
        if command is not None
        and getattr(command, _SYNCED_GENERATION_ATTR, None) != generation
    ]
    if not pending:
        return

    loaded = get_loaded_plugins()
    for command_name, command in pending:
        command.params = [
            param
            for param in command.params
            if getattr(param, "_contextualize_plugin_name", None) is None
        ]
        synced: set[str] = set()
        for plugin in loaded:
            hook = plugin.register_cli_options
            if hook is None:
                continue
            marker = f"{plugin.name}:{plugin.origin}:{command_name}"
            if marker in synced:
                continue
            existing_ids = {id(param) for param in command.params}
            try:
                hook(command_name, command)
            except Exception as exc:
                _warn(
                    f"plugin '{plugin.name}' cli registration failed for '{command_name}': {exc}"
                )
                continue
            added_param = False
            for param in command.params:
                if id(param) in existing_ids:
                    continue
                setattr(param, "_contextualize_plugin_name", plugin.name)
                added_param = True
            if added_param:
                synced.add(marker)
        setattr(command, _SYNCED_PLUGINS_ATTR, synced)
        setattr(command, _SYNCED_GENERATION_ATTR, generation)


def collect_plugin_cli_overrides(
    command_name: str,
    params: dict[str, Any],
    *,
    command: click.Command | None = None,
) -> dict[str, Any] | None:
    if (
        command is not None
        and not plugins_loaded()
        and getattr(command, _SYNCED_GENERATION_ATTR, None) != plugin_cache_generation()
    ):
        return None
    overrides: dict[str, Any] = {}
    for plugin in get_loaded_plugins():
        hook = plugin.collect_cli_overrides
        if hook is None:
            continue
        try:
            raw_mapping = hook(command_name, params)
        except Exception as exc:
            raise click.ClickException(
                f"plugin '{plugin.name}' cli override collection failed: {exc}"
            ) from exc
        if raw_mapping is None:
            continue
        if not isinstance(raw_mapping, dict):
            raise click.ClickException(
                f"plugin '{plugin.name}' cli override collection must return a mapping"
            )
        if raw_mapping:
            overrides[plugin.name] = dict(raw_mapping)
    return overrides or None


def loaded_transcription_providers() -> tuple[Any, ...]:
    providers: list[Any] = []
    for plugin in get_loaded_plugins():
        providers.extend(plugin.transcription_providers)
    return tuple(providers)


def loaded_transcription_gates() -> tuple[Any, ...]:
    gates: list[Any] = []
    for plugin in get_loaded_plugins():
        gates.extend(plugin.transcription_gates)
    return tuple(gates)


def sync_plugin_root_commands(root: click.Group) -> None:
    generation = plugin_cache_generation()
    if getattr(root, _ROOT_GENERATION_ATTR, None) == generation:
        return

    prior_names = set(getattr(root, _PLUGIN_ROOT_NAMES_ATTR, set()))
    for name in prior_names:
        root.commands.pop(name, None)

    registered: set[str] = set()
    added_names: set[str] = set()
    for plugin in get_loaded_plugins():
        hook = plugin.register_command
        if hook is None:
            continue
        marker = f"{plugin.name}:{plugin.origin}"
        if marker in registered:
            continue
        before = set(root.commands)
        try:
            hook(root)
        except Exception as exc:
            _warn(f"plugin '{plugin.name}' register_command failed: {exc}")
            continue
        added_names.update(set(root.commands) - before)
        registered.add(marker)
    setattr(root, _ROOT_COMMANDS_ATTR, registered)
    setattr(root, _PLUGIN_ROOT_NAMES_ATTR, added_names)
    setattr(root, _ROOT_GENERATION_ATTR, generation)
