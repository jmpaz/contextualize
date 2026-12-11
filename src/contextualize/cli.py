import io
import json
import os
import re
import sys
from contextlib import redirect_stderr
from dataclasses import dataclass
from collections.abc import Sequence

import click
from click.formatting import term_len
from click.shell_completion import CompletionItem, FishComplete, add_completion_class

from .clipboard import (
    ClipboardDelivery,
    ClipboardError,
    copy_to_clipboard,
    paste_from_clipboard,
    save_unconfirmed_output,
)
from .render.text import process_text
from .utils import add_prompt_wrappers, count_tokens, wrap_text

COMMAND_GROUPS = (
    ("Sources", ("cat", "map", "shell", "paste")),
    ("Manifest", ("hydrate", "payload")),
    ("Context Registry", ("contexts",)),
    ("Serve", ("show", "links", "status")),
    ("Plugins", ("plugins", "auth")),
)

_SERVE_STATE_EXIT_NONZERO = {"not-found", "unresolvable-source"}
HELP_COL_MAX = 30
HELP_COL_SPACING = 2

GLOBAL_OPTION_LABELS = (
    ("prompt", "--prompt"),
    ("wrap_short", "-w"),
    ("wrap_mode", "--wrap"),
    ("verbose", "--verbose"),
    ("quiet", "--quiet"),
    ("copy", "--copy"),
    ("staged_copy", "--staged-copy"),
    ("count_only", "--count"),
    ("copy_segments", "--copy-segments"),
    ("write_file", "--write-file"),
    ("token_target", "--token-target"),
    ("md_model", "--md-model"),
    ("md_image_provider", "--md-image-provider"),
    ("codex_app_server_command", "--codex-app-server-command"),
    ("spec_jobs", "--spec-jobs"),
    ("media_jobs", "--media-jobs"),
    ("transcription_jobs", "--transcription-jobs"),
    ("download_jobs", "--download-jobs"),
    ("output_position", "--position"),
    ("append_flag", "--after"),
    ("prepend_flag", "--before"),
)

GLOBAL_OPTION_DEFAULTS = {
    "prompt": (),
    "wrap_short": False,
    "wrap_mode": None,
    "verbose": False,
    "quiet": False,
    "copy": False,
    "staged_copy": False,
    "count_only": False,
    "copy_segments": None,
    "write_file": None,
    "token_target": "cl100k_base",
    "md_model": None,
    "md_image_provider": None,
    "codex_app_server_command": None,
    "spec_jobs": None,
    "media_jobs": None,
    "transcription_jobs": None,
    "download_jobs": None,
    "output_position": None,
    "append_flag": False,
    "prepend_flag": False,
}
HYDRATE_IGNORED_GLOBAL_OPTION_NAMES = {
    "prompt",
    "wrap_short",
    "wrap_mode",
    "copy",
    "staged_copy",
    "count_only",
    "copy_segments",
    "write_file",
    "output_position",
    "append_flag",
    "prepend_flag",
}

_STDIN_URL_RE = re.compile(r"https?://[^\s<>'\"`]+")
_STDIN_URL_TRAILING = ".,;:!?"


def _normalize_stdin_url(candidate: str) -> str:
    value = candidate.strip()
    if value.startswith("<") and value.endswith(">") and len(value) > 2:
        value = value[1:-1]
    value = value.rstrip(_STDIN_URL_TRAILING)
    while value:
        if value.endswith(")") and value.count("(") < value.count(")"):
            value = value[:-1]
            continue
        if value.endswith("]") and value.count("[") < value.count("]"):
            value = value[:-1]
            continue
        if value.endswith("}") and value.count("{") < value.count("}"):
            value = value[:-1]
            continue
        if value.endswith(">"):
            value = value[:-1]
            continue
        break
    return value


def _extract_stdin_urls(text: str) -> tuple[str, ...]:
    if not text:
        return ()
    seen: set[str] = set()
    urls: list[str] = []
    for match in _STDIN_URL_RE.finditer(text):
        url = _normalize_stdin_url(match.group(0))
        if not url or url in seen:
            continue
        seen.add(url)
        urls.append(url)
    return tuple(urls)


def _stdin_is_capturable() -> bool:
    """True only when stdin carries real piped/redirected data — a pipe (FIFO)
    or a regular file. A tty has no piped data; a socket or other stream may
    never send EOF, so reading it would block indefinitely (e.g. under
    ``direnv exec`` or some non-interactive launchers)."""
    if sys.stdin.isatty():
        return False
    try:
        import stat

        mode = os.fstat(sys.stdin.fileno()).st_mode
    except (OSError, ValueError):
        return False
    return stat.S_ISFIFO(mode) or stat.S_ISREG(mode)


@dataclass
class _TraceRef:
    path: str
    file_content: str
    original_file_content: str


def _hydrate_trace_refs(plan, read_from_dest: bool) -> list[_TraceRef]:
    refs: list[_TraceRef] = []
    for dest, content in plan.files_to_write:
        refs.append(
            _TraceRef(
                path=str(dest),
                file_content=content,
                original_file_content=content,
            )
        )
    for dest, source in plan.files_to_copy:
        target = dest if read_from_dest else source
        text = ""
        try:
            with open(target, "r", encoding="utf-8") as fh:
                text = fh.read()
        except (OSError, UnicodeDecodeError):
            pass
        refs.append(
            _TraceRef(
                path=str(dest),
                file_content=text,
                original_file_content=text,
            )
        )
    for dest, source in plan.files_to_symlink:
        target = dest if read_from_dest else source
        text = ""
        try:
            with open(target, "r", encoding="utf-8") as fh:
                text = fh.read()
        except (OSError, UnicodeDecodeError):
            pass
        refs.append(
            _TraceRef(
                path=str(dest),
                file_content=text,
                original_file_content=text,
            )
        )
    return refs


def _write_bold_section(
    formatter: click.HelpFormatter, title: str, records: list[tuple[str, str]]
) -> None:
    if not records:
        return
    formatter.write("\n")
    formatter.write(click.style(title, bold=True) + "\n")
    formatter.indent()
    formatter.write_dl(records, col_max=HELP_COL_MAX, col_spacing=HELP_COL_SPACING)
    formatter.dedent()


def _collect_used_global_option_labels(
    ctx: click.Context,
    *,
    only_names: set[str] | None = None,
) -> list[str]:
    parent = ctx.parent
    if parent is None:
        return []
    while parent.parent is not None:
        parent = parent.parent
    get_source = getattr(parent, "get_parameter_source", None)
    used: list[str] = []
    if callable(get_source):
        for name, label in GLOBAL_OPTION_LABELS:
            if only_names is not None and name not in only_names:
                continue
            if name not in parent.params:
                continue
            if get_source(name) == click.core.ParameterSource.COMMANDLINE:
                used.append(label)
        return used
    for name, label in GLOBAL_OPTION_LABELS:
        if only_names is not None and name not in only_names:
            continue
        if name not in parent.params:
            continue
        if parent.params.get(name) != GLOBAL_OPTION_DEFAULTS.get(name):
            used.append(label)
    return used


def _command_help_limit(formatter: click.HelpFormatter, names: Sequence[str]) -> int:
    if not names:
        return 45
    max_name = max(term_len(name) for name in names)
    first_col = min(max_name, HELP_COL_MAX) + HELP_COL_SPACING
    return max(formatter.width - first_col - 2, 10)


_PLUGIN_CLI_COMMANDS = frozenset({"cat", "hydrate", "payload", "contexts"})
_PLUGIN_CMD_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


def _prune_stale_plugin_params(command: click.Command) -> None:
    synced_gen = getattr(command, "_contextualize_synced_cli_generation", None)
    if synced_gen is None:
        return
    from .plugins.loader import plugin_cache_generation

    if synced_gen == plugin_cache_generation():
        return
    command.params = [
        param
        for param in command.params
        if getattr(param, "_contextualize_plugin_name", None) is None
    ]
    setattr(command, "_contextualize_synced_cli_generation", None)
    setattr(command, "_contextualize_synced_cli_plugins", set())


class OrderedGroup(click.Group):
    def __init__(
        self,
        *args,
        commands_order: Sequence[str] | None = None,
        command_groups: Sequence[tuple[str, Sequence[str]]] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._commands_order = list(commands_order or [])
        self._command_groups = [
            (title, set(commands)) for title, commands in (command_groups or [])
        ]

    def _builtin_command_names(self) -> set[str]:
        plugin_names = set(getattr(self, "_contextualize_plugin_root_names", ()))
        return (set(self.commands) - plugin_names) | {"auth"}

    def list_commands(self, ctx: click.Context) -> list[str]:
        self._sync_dynamic_commands()
        if not self._commands_order:
            return super().list_commands(ctx)
        ordered = [name for name in self._commands_order if name in self.commands]
        remaining = [
            name
            for name in super().list_commands(ctx)
            if name not in self._commands_order
        ]
        return ordered + remaining

    def get_command(self, ctx: click.Context, cmd_name: str):
        if cmd_name == "auth":
            from .plugins.auth import sync_plugin_auth_group

            sync_plugin_auth_group(self)
            return super().get_command(ctx, cmd_name)
        plugin_names = set(getattr(self, "_contextualize_plugin_root_names", ()))
        if cmd_name in self.commands and cmd_name not in plugin_names:
            command = self.commands[cmd_name]
            _prune_stale_plugin_params(command)
            return command
        self._sync_dynamic_commands()
        return super().get_command(ctx, cmd_name)

    def _sync_dynamic_commands(self) -> None:
        from .plugins.auth import sync_plugin_auth_group
        from .plugins.cli import sync_plugin_cli_commands, sync_plugin_root_commands

        sync_plugin_auth_group(self)
        sync_plugin_cli_commands(self)
        sync_plugin_root_commands(self)

    def format_commands(
        self, ctx: click.Context, formatter: click.HelpFormatter
    ) -> None:
        if not self._command_groups:
            return super().format_commands(ctx, formatter)
        command_entries: list[tuple[str | None, str, click.Command]] = []
        for subcommand in self.list_commands(ctx):
            cmd = self.get_command(ctx, subcommand)
            if cmd is None or cmd.hidden:
                continue
            group_title = None
            for title, command_set in self._command_groups:
                if subcommand in command_set:
                    group_title = title
                    break
            command_entries.append((group_title, subcommand, cmd))
        if not command_entries:
            return
        grouped_records: dict[str, list[tuple[str, click.Command]]] = {
            title: [] for title, _ in self._command_groups
        }
        other_records: list[tuple[str, click.Command]] = []
        for group_title, name, cmd in command_entries:
            if group_title is None:
                other_records.append((name, cmd))
            else:
                grouped_records[group_title].append((name, cmd))
        for title, _ in self._command_groups:
            entries = grouped_records[title]
            if not entries:
                continue
            names = [name for name, _ in entries]
            limit = _command_help_limit(formatter, names)
            rows = [
                (name, cmd.get_short_help_str(limit=limit)) for name, cmd in entries
            ]
            _write_bold_section(formatter, title.upper(), rows)
        if other_records:
            names = [name for name, _ in other_records]
            limit = _command_help_limit(formatter, names)
            rows = [
                (name, cmd.get_short_help_str(limit=limit))
                for name, cmd in other_records
            ]
            _write_bold_section(formatter, "OTHER", rows)


class PluginGroupedCommand(click.Command):
    def format_options(
        self, ctx: click.Context, formatter: click.HelpFormatter
    ) -> None:
        root_command = ctx.find_root().command
        if isinstance(root_command, click.Group):
            from .plugins.cli import sync_plugin_cli_commands

            sync_plugin_cli_commands(root_command)
        option_records: list[tuple[str | None, tuple[str, str]]] = []
        for param in self.get_params(ctx):
            if not isinstance(param, click.Option) or param.hidden:
                continue
            record = param.get_help_record(ctx)
            if record is None:
                continue
            plugin_name = getattr(param, "_contextualize_plugin_name", None)
            if not isinstance(plugin_name, str) or not plugin_name.strip():
                plugin_name = None
            option_records.append((plugin_name, record))

        if not option_records:
            return

        core_records = [
            record for plugin_name, record in option_records if plugin_name is None
        ]
        plugin_records: dict[str, list[tuple[str, str]]] = {}
        plugin_order: list[str] = []
        for plugin_name, record in option_records:
            if plugin_name is None:
                continue
            if plugin_name not in plugin_records:
                plugin_records[plugin_name] = []
                plugin_order.append(plugin_name)
            plugin_records[plugin_name].append(record)

        if core_records:
            with formatter.section("Options"):
                formatter.write_dl(
                    core_records, col_max=HELP_COL_MAX, col_spacing=HELP_COL_SPACING
                )

        for plugin_name in plugin_order:
            title = f"plugin: {plugin_name}"
            _write_bold_section(formatter, title, plugin_records[plugin_name])


def _video_frame_options(command):
    command = click.option(
        "--video-frame-max",
        type=int,
        default=None,
        help="Maximum sampled video frames per video.",
    )(command)
    command = click.option(
        "--video-frame-descriptions/--no-video-frame-descriptions",
        "video_frame_descriptions",
        default=None,
        help="Enable or disable generated descriptions for sampled video frames.",
    )(command)
    command = click.option(
        "--video-frame-mode",
        type=click.Choice(["duration", "speech"], case_sensitive=False),
        default=None,
        help="Sample video frames by duration or speech segment boundaries.",
    )(command)
    command = click.option(
        "--video-frames/--no-video-frames",
        "video_frames",
        default=None,
        help="Enable or disable sampled video frame extraction.",
    )(command)
    return command


def _video_cli_overrides(
    params: dict[str, object],
) -> dict[str, dict[str, object]] | None:
    video: dict[str, object] = {}
    if params.get("video_frames") is not None:
        video["frames"] = bool(params.get("video_frames"))
    mode = params.get("video_frame_mode")
    if isinstance(mode, str) and mode:
        video["frame-mode"] = mode.lower()
    if params.get("video_frame_descriptions") is not None:
        video["frame-descriptions"] = bool(params.get("video_frame_descriptions"))
    frame_max = params.get("video_frame_max")
    if frame_max is not None:
        try:
            parsed = int(frame_max)
        except (TypeError, ValueError) as exc:
            raise click.BadParameter("must be an integer") from exc
        if parsed <= 0:
            raise click.BadParameter("must be greater than 0")
        video["frame-max"] = parsed
    return {"video": video} if video else None


def _merge_cli_overrides(
    *mappings: dict[str, object] | None,
) -> dict[str, object] | None:
    merged: dict[str, object] = {}
    for mapping in mappings:
        if not mapping:
            continue
        for key, value in mapping.items():
            if isinstance(value, dict):
                current = merged.get(key)
                if isinstance(current, dict):
                    current.update(value)
                else:
                    merged[key] = dict(value)
            else:
                merged[key] = value
    return merged or None


def validate_prompt(ctx, param, value):
    """
    Ensure at most two prompt strings are provided.
    """
    if len(value) > 2:
        raise click.BadParameter("At most two prompt strings are allowed.")
    return value


def _classify_root_options(params, help_names):
    """Split a group's options into (all option strings, value-taking ones).

    An option takes a value unless it is a boolean/count flag. The help option
    is excluded so ``--help`` after a subcommand still reaches that subcommand.
    """
    all_opts: set[str] = set()
    value_opts: set[str] = set()
    for param in params:
        if not isinstance(param, click.Option):
            continue
        takes_value = not (param.is_flag or param.count)
        for opt in (*param.opts, *param.secondary_opts):
            if opt in help_names:
                continue
            all_opts.add(opt)
            if takes_value:
                value_opts.add(opt)
    return all_opts, value_opts


def _find_subcommand(args, known_commands, value_opts):
    """Locate an explicit subcommand and note whether a positional ref appears.

    Each value-option's value is skipped so a value that happens to match a
    command name is not mistaken for the subcommand.
    """
    i = 0
    n = len(args)
    has_positional = False
    while i < n:
        arg = args[i]
        if arg in known_commands:
            return i, has_positional
        if arg in value_opts and i + 1 < n:
            i += 2
            continue
        if not arg.startswith("-"):
            has_positional = True
        i += 1
    return None, has_positional


def _first_positional_token(args, value_opts):
    i = 0
    n = len(args)
    while i < n:
        arg = args[i]
        if arg == "--":
            return args[i + 1] if i + 1 < n else None
        if arg in value_opts and i + 1 < n:
            i += 2
            continue
        if not arg.startswith("-"):
            return arg
        i += 1
    return None


def _command_option_sets(group, ctx, args, sub_idx):
    option_strings: set[str] = set()
    value_options: set[str] = set()
    command = group.get_command(ctx, args[sub_idx])
    remaining = iter(args[sub_idx + 1 :])
    while command is not None:
        _prune_stale_plugin_params(command)
        for param in command.params:
            if isinstance(param, click.Option):
                opts = (*param.opts, *param.secondary_opts)
                option_strings.update(opts)
                if not (param.is_flag or param.count):
                    value_options.update(opts)
        if not isinstance(command, click.Group):
            break
        names = set(command.commands)
        name = next((arg for arg in remaining if arg in names), None)
        command = command.commands.get(name) if name else None
    return option_strings, value_options


def _args_need_plugin_cli_sync(args_tail, known_opts, value_opts, help_names) -> bool:
    short_opts = {
        o for o in known_opts if len(o) == 2 and o[0] == "-" and o[1] != "-"
    }
    short_value_opts = {o for o in short_opts if o in value_opts}
    i = 0
    n = len(args_tail)
    while i < n:
        arg = args_tail[i]
        if arg == "--":
            return False
        if arg in help_names:
            return True
        if arg.startswith("--"):
            opt_name, has_eq, _ = arg.partition("=")
            if opt_name not in known_opts:
                return True
            if opt_name in value_opts and not has_eq and i + 1 < n:
                i += 2
                continue
        elif arg.startswith("-") and len(arg) > 1:
            if arg in known_opts:
                if arg in value_opts and i + 1 < n:
                    i += 2
                    continue
            else:
                chars = arg[1:]
                j = 0
                while j < len(chars):
                    opt = f"-{chars[j]}"
                    if opt not in short_opts:
                        return True
                    if opt in short_value_opts:
                        if j + 1 == len(chars) and i + 1 < n:
                            i += 1
                        break
                    j += 1
        i += 1
    return False


def _command_option_strings(group, ctx, args, sub_idx):
    option_strings, _ = _command_option_sets(group, ctx, args, sub_idx)
    return option_strings


def _forward_root_options(args, sub_idx, all_opts, value_opts):
    """Move global options trailing the command to before it, where Click's
    group parser can consume them. Handles ``--opt=val``, value options, and
    short clusters such as ``-cw``."""
    short_opts = {o for o in all_opts if len(o) == 2 and o[0] == "-" and o[1] != "-"}
    short_value_opts = {o for o in short_opts if o in value_opts}
    to_move: list[str] = []
    remaining: list[str] = []
    i = sub_idx + 1
    n = len(args)
    while i < n:
        arg = args[i]
        if arg.startswith("--"):
            option_name, has_eq, _value = arg.partition("=")
            if option_name in all_opts:
                to_move.append(arg)
                if (
                    option_name in value_opts
                    and not has_eq
                    and i + 1 < n
                    and not args[i + 1].startswith("-")
                ):
                    to_move.append(args[i + 1])
                    i += 1
            else:
                remaining.append(arg)
        elif arg.startswith("-") and len(arg) > 2:
            chars = arg[1:]
            expanded: list[str] = []
            consumed_next = False
            j = 0
            valid_cluster = True
            while j < len(chars):
                opt = f"-{chars[j]}"
                if opt not in short_opts:
                    valid_cluster = False
                    break
                expanded.append(opt)
                if opt in short_value_opts:
                    remainder = chars[j + 1 :]
                    if remainder:
                        expanded.append(remainder)
                    elif i + 1 < n and not args[i + 1].startswith("-"):
                        expanded.append(args[i + 1])
                        consumed_next = True
                    j = len(chars)
                    break
                j += 1
            if valid_cluster:
                to_move.extend(expanded)
                if consumed_next:
                    i += 1
            else:
                remaining.append(arg)
        elif arg in all_opts:
            to_move.append(arg)
            if arg in value_opts and i + 1 < n and not args[i + 1].startswith("-"):
                to_move.append(args[i + 1])
                i += 1
        else:
            remaining.append(arg)
        i += 1
    if not to_move:
        return args
    return args[:sub_idx] + to_move + [args[sub_idx]] + remaining


@add_completion_class
class _FishComplete(FishComplete):
    """Click's fish script splits each completion on every comma, truncating
    values such as brace expansions (``{a,b``); split only on the type separator."""

    source_template = FishComplete.source_template.replace(
        'string split ","', 'string split -m 1 ","'
    )


def _complete_paths(ctx, param, incomplete):
    return [CompletionItem(incomplete, type="file")]


DEFAULT_COMMAND = "cat"


class DefaultCommandGroup(OrderedGroup):
    """Root group that makes ``cat`` the implicit command.

    Before Click parses, the argv is rewritten twice:

    1. When the leading token is not a known subcommand yet a positional ref is
       present, ``cat`` is prepended, so ``contextualize file.txt`` behaves like
       ``contextualize cat file.txt``. A token naming a subcommand wins; a file
       named like a command is reached via ``contextualize cat name`` or ``./name``.
    2. Global options trailing the (explicit or injected) command are moved in
       front of it, where the group parser can consume them, unless the
       command defines the same option itself.
    """

    def parse_args(self, ctx, args):
        if not ctx.resilient_parsing:
            args = self._route(ctx, list(args))
        return super().parse_args(ctx, args)

    def _route(self, ctx, args):
        help_names = set(ctx.help_option_names or ())
        all_opts, value_opts = _classify_root_options(self.get_params(ctx), help_names)
        builtin_commands = self._builtin_command_names()

        sub_idx, has_positional = _find_subcommand(args, builtin_commands, value_opts)
        if sub_idx is None:
            if not has_positional:
                return args
            first_pos = _first_positional_token(args, value_opts)
            if first_pos is not None and _PLUGIN_CMD_NAME_RE.fullmatch(first_pos):
                from .plugins.cli import sync_plugin_root_commands
                from .plugins.loader import get_plugin_entrypoints

                if get_plugin_entrypoints():
                    sync_plugin_root_commands(self)
                    known_commands = set(self.commands) | {"auth"}
                    sub_idx, has_positional = _find_subcommand(
                        args, known_commands, value_opts
                    )
            if sub_idx is None:
                args = [DEFAULT_COMMAND, *args]
                sub_idx = 0

        cmd_name = args[sub_idx]
        if cmd_name == "auth":
            from .plugins.auth import sync_plugin_auth_group

            sync_plugin_auth_group(self)

        command_opts, command_value_opts = _command_option_sets(
            self, ctx, args, sub_idx
        )
        if cmd_name in _PLUGIN_CLI_COMMANDS and _args_need_plugin_cli_sync(
            args[sub_idx + 1 :],
            all_opts | command_opts,
            value_opts | command_value_opts,
            help_names,
        ):
            from .plugins.cli import sync_plugin_cli_commands

            sync_plugin_cli_commands(self)
            command_opts, _ = _command_option_sets(self, ctx, args, sub_idx)

        return _forward_root_options(args, sub_idx, all_opts - command_opts, value_opts)

    def shell_complete(self, ctx, incomplete):
        items = super().shell_complete(ctx, incomplete)
        if incomplete.startswith("-"):
            return items
        return [*items, *_complete_paths(ctx, None, incomplete)]


@click.group(
    cls=DefaultCommandGroup,
    commands_order=[
        "cat",
        "map",
        "shell",
        "paste",
        "hydrate",
        "contexts",
        "payload",
        "plugins",
        "auth",
    ],
    command_groups=COMMAND_GROUPS,
    invoke_without_command=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)
@click.option(
    "-p",
    "--prompt",
    multiple=True,
    callback=validate_prompt,
    help=(
        "Up to two prompt strings. Provide one to prepend, and "
        "an optional second one to append to command output."
    ),
)
@click.option("-w", "wrap_short", is_flag=True, help="Wrap output as 'md'.")
@click.option(
    "--wrap",
    "wrap_mode",
    is_flag=False,
    flag_value="xml",
    default=None,
    help=(
        "Wrap output as 'md' or 'xml'. If used without a value, defaults to 'xml'. "
        "If omitted, no wrapping is done."
    ),
)
@click.option(
    "-c",
    "--copy",
    is_flag=True,
    help="Copy output to clipboard instead of printing to console. Prints labeled token count.",
)
@click.option(
    "-s",
    "--staged-copy",
    is_flag=True,
    help="With --prompt and a copy mode, copy preprompt, content, and postprompt in stages.",
)
@click.option(
    "--count",
    "count_only",
    is_flag=True,
    help="Dry run of --copy. Counts and prints # of tokens in output.",
)
@click.option(
    "--copy-segments",
    type=int,
    help="Copy output in segments with max tokens per segment. Mutually exclusive with --copy and --count.",
)
@click.option(
    "--write-file",
    type=click.Path(),
    help="Optional output file path (overrides clipboard/console output).",
)
@click.option(
    "--token-target",
    default="cl100k_base",
    show_default=True,
    help="Encoding/model to use for token counts (e.g., cl100k_base, gpt-4o-mini, claude-3-5-sonnet-20241022).",
)
@click.option(
    "--md-model",
    default=None,
    help="Override OPENAI_MODEL for OpenRouter media descriptions.",
)
@click.option(
    "--md-image-provider",
    type=click.Choice(["auto", "app-server", "openrouter"], case_sensitive=False),
    default=None,
    help=(
        "Image description provider. Overrides CONTEXTUALIZE_MD_IMAGE_PROVIDER "
        "(default: auto); an explicit provider never falls back to the other."
    ),
)
@click.option(
    "--codex-app-server-command",
    default=None,
    help=(
        "Command used to start codex app-server for image descriptions "
        "(default: 'codex app-server --listen stdio://')."
    ),
)
@click.option(
    "--spec-jobs",
    type=click.IntRange(1, 64),
    default=None,
    help=(
        "Parallel file-spec resolution jobs. Overrides "
        "CONTEXTUALIZE_PAYLOAD_SPEC_JOBS (default: 8)."
    ),
)
@click.option(
    "--media-jobs",
    type=click.IntRange(1, 64),
    default=None,
    help=(
        "Parallel embedded/media processing jobs. Overrides "
        "CONTEXTUALIZE_PAYLOAD_MEDIA_JOBS (default: 4)."
    ),
)
@click.option(
    "--transcription-jobs",
    type=click.IntRange(1, 64),
    default=None,
    help=(
        "Concurrent transcription requests. Overrides "
        "CONTEXTUALIZE_TRANSCRIPTION_JOBS (default: 2)."
    ),
)
@click.option(
    "--download-jobs",
    type=click.IntRange(1, 64),
    default=None,
    help=(
        "Concurrent media downloads. Overrides "
        "CONTEXTUALIZE_MEDIA_DOWNLOAD_JOBS (default: 2)."
    ),
)
@click.option(
    "--verbose",
    is_flag=True,
    help="Enable provider progress logs on stderr.",
)
@click.option(
    "--quiet",
    is_flag=True,
    help="Disable provider progress logs on stderr.",
)
@click.option(
    "--position",
    "output_position",
    type=click.Choice(["append", "prepend"], case_sensitive=False),
    default=None,
    help="Where to place this command's output relative to piped stdin",
)
@click.option(
    "--after", "-a", "append_flag", is_flag=True, help="same as --position append"
)
@click.option(
    "--before", "-b", "prepend_flag", is_flag=True, help="same as --position prepend"
)
@click.pass_context
def cli(
    ctx,
    prompt,
    wrap_short,
    wrap_mode,
    copy,
    staged_copy,
    count_only,
    copy_segments,
    write_file,
    token_target,
    md_model,
    md_image_provider,
    codex_app_server_command,
    spec_jobs,
    media_jobs,
    transcription_jobs,
    download_jobs,
    verbose,
    quiet,
    output_position,
    append_flag,
    prepend_flag,
):
    """
    Contextualize CLI - model context preparation utility

    Refs given without a subcommand run `cat`, so `contextualize file.txt` is
    shorthand for `contextualize cat file.txt`. A subcommand name wins over a
    same-named path; reach such a path via `cat name` or `./name`.
    """
    ctx.ensure_object(dict)
    ctx.obj["prompt"] = prompt
    ctx.obj["wrap_mode"] = "md" if wrap_short else wrap_mode
    ctx.obj["copy"] = copy
    ctx.obj["staged_copy"] = staged_copy
    ctx.obj["count_only"] = count_only
    ctx.obj["copy_segments"] = copy_segments
    ctx.obj["write_file"] = write_file
    ctx.obj["token_target"] = token_target
    if verbose and quiet:
        raise click.BadParameter("use --verbose or --quiet, not both")
    verbose_logging = bool(verbose and not quiet)
    ctx.obj["verbose_logging"] = verbose_logging
    ctx.obj["quiet"] = quiet
    if md_model is not None:
        model = md_model.strip()
        if not model:
            raise click.BadParameter("--md-model cannot be empty")
        os.environ["OPENAI_MODEL"] = model
    ctx.obj["md_model"] = md_model
    if md_image_provider is not None:
        provider_mode = md_image_provider.strip().lower()
        if not provider_mode:
            raise click.BadParameter("--md-image-provider cannot be empty")
        os.environ["CONTEXTUALIZE_MD_IMAGE_PROVIDER"] = provider_mode
    ctx.obj["md_image_provider"] = md_image_provider
    if codex_app_server_command is not None:
        command = codex_app_server_command.strip()
        if not command:
            raise click.BadParameter("--codex-app-server-command cannot be empty")
        os.environ["CODEX_APP_SERVER_COMMAND"] = command
    ctx.obj["codex_app_server_command"] = codex_app_server_command
    ctx.obj["spec_jobs"] = spec_jobs
    ctx.obj["media_jobs"] = media_jobs
    if append_flag and prepend_flag:
        raise click.BadParameter("use -a or -b, not both")
    if copy and copy_segments:
        raise click.BadParameter("--copy and --copy-segments are mutually exclusive")
    if copy and count_only:
        raise click.BadParameter("--copy and --count are mutually exclusive")
    if count_only and copy_segments:
        raise click.BadParameter("--count and --copy-segments are mutually exclusive")
    if staged_copy and not (copy or copy_segments):
        raise click.BadParameter("--staged-copy requires --copy or --copy-segments")
    if staged_copy and not prompt:
        raise click.BadParameter("--staged-copy requires --prompt")
    if staged_copy and write_file:
        raise click.BadParameter("--staged-copy cannot be used with --write-file")

    from .progress import reset_progress
    from .run_metadata import reset_run_metadata
    from .runtime import (
        set_media_download_jobs,
        set_payload_media_jobs,
        set_payload_spec_jobs,
        set_transcription_jobs,
    )

    reset_progress()
    reset_run_metadata()
    set_payload_spec_jobs(spec_jobs)
    set_payload_media_jobs(media_jobs)
    set_transcription_jobs(transcription_jobs)
    set_media_download_jobs(download_jobs)
    _set_progress_logging(ctx, verbose_logging)
    ctx.call_on_close(lambda: _finish_run(ctx))

    if append_flag:
        output_pos = "append"
    elif prepend_flag:
        output_pos = "prepend"
    else:
        output_pos = output_position or "append"

    ctx.obj["output_pos"] = output_pos

    stdin_data = ""
    stdin_binary_path: str | None = None
    if _stdin_is_capturable():
        raw = sys.stdin.buffer.read()
        if raw:
            from .references.helpers import detect_media_suffix

            suffix = detect_media_suffix(raw[:32])
            if suffix:
                import shutil
                import tempfile

                tmpdir = tempfile.mkdtemp()
                stdin_binary_path = os.path.join(tmpdir, "stdin" + suffix)
                with open(stdin_binary_path, "wb") as f:
                    f.write(raw)
                ctx.call_on_close(
                    lambda _dir=tmpdir: shutil.rmtree(_dir, ignore_errors=True)
                )
            else:
                stdin_data = raw.decode("utf-8", errors="replace")
    ctx.obj["stdin_data"] = stdin_data
    ctx.obj["stdin_binary_path"] = stdin_binary_path

    if ctx.invoked_subcommand is None and not stdin_data and not stdin_binary_path:
        if prompt:
            ctx.obj["prompt_only"] = True
        else:
            click.echo(ctx.get_help())
            ctx.exit()


def _set_progress_logging(ctx, enabled: bool) -> None:
    from .progress import set_live_progress
    from .runtime import set_verbose_logging

    progress_enabled = bool(enabled)
    ctx.obj["verbose_logging"] = progress_enabled
    set_verbose_logging(progress_enabled)
    set_live_progress(progress_enabled)


def _use_default_hydrate_progress(ctx, *, quiet: bool) -> None:
    _set_progress_logging(ctx, not (quiet or ctx.obj.get("quiet", False)))


def _use_default_cat_progress(ctx, *, trace: bool, json_output: bool) -> None:
    if ctx.obj.get("quiet", False):
        return
    emits_payload_to_stdout = json_output or not (
        trace
        or ctx.obj.get("write_file")
        or ctx.obj.get("copy")
        or ctx.obj.get("copy_segments")
        or ctx.obj.get("count_only")
    )
    if not emits_payload_to_stdout:
        _set_progress_logging(ctx, True)


def _echo_result(ctx, message: str) -> None:
    from .progress import live_progress_active

    if live_progress_active():
        ctx.obj.setdefault("result_messages", []).append(message)
    else:
        click.echo(message)


def _finish_run(ctx) -> None:
    from .progress import flush_progress_summary, set_live_progress

    set_live_progress(False)
    flush_progress_summary(enabled=bool(ctx.obj.get("verbose_logging")))
    for message in ctx.obj.get("result_messages", ()):
        click.echo(message)
    ctx.obj["result_messages"] = []
    try:
        from .render.codex import close_shared_codex_app_server_sessions

        close_shared_codex_app_server_sessions()
    except Exception:
        pass


class _CopySession:
    def __init__(self, ctx, full_output: str) -> None:
        self._ctx = ctx
        self._full_output = full_output
        self._deliveries: list[ClipboardDelivery] = []

    def copy(self, text: str, stage: str) -> ClipboardDelivery:
        try:
            delivery = copy_to_clipboard(text)
        except ClipboardError as exc:
            raise self._failure(f"Could not copy {stage} to clipboard: {exc}") from exc
        self._deliveries.append(delivery)
        return delivery

    def wait_before(self, next_stage: str) -> None:
        from .utils import wait_for_enter

        if not wait_for_enter():
            click.echo(err=True)
            raise self._failure(f"Copying interrupted before {next_stage}.")

    def finish(self) -> None:
        if all(delivery.confirmed for delivery in self._deliveries):
            return
        try:
            path = save_unconfirmed_output(self._full_output)
        except OSError as exc:
            _echo_result(self._ctx, f"Could not keep a copy of the output: {exc}")
            return
        _echo_result(self._ctx, f"Kept a copy at {path}.")

    def _failure(self, reason: str) -> click.ClickException:
        try:
            path = save_unconfirmed_output(self._full_output)
        except OSError as exc:
            click.echo(self._full_output)
            return click.ClickException(
                f"{reason}\nCould not save the output ({exc}); "
                "printed it to stdout instead."
            )
        return click.ClickException(f"{reason}\nFull output saved to {path}")


@cli.result_callback()
@click.pass_context
def process_output(ctx, subcommand_output, *args, **kwargs):
    """
    Process subcommand output or piped input:
      1. If output is empty, try to use any captured stdin.
      2. Apply wrap mode.
      3. Insert prompt string(s).
      4. Count tokens on the fully composed text.
      5. Write the final text to file, clipboard, or console.
    """
    from .run_metadata import flush_run_metadata

    flush_run_metadata()

    stdin_data = ctx.obj.get("stdin_data", "")
    position = ctx.obj.get("output_pos", "append")
    prompts = ctx.obj["prompt"]
    no_subcmd = ctx.invoked_subcommand is None
    prompt_only = ctx.obj.get("prompt_only", False)
    max_tokens_budget = ctx.obj.get("max_tokens")
    staged_copy = ctx.obj.get("staged_copy", False)
    before_prompt = ""
    after_prompt = ""
    content_output = ""
    raw_text = ""

    if subcommand_output and stdin_data:
        # pipeline: wrap and prompt only the new content
        raw_text = subcommand_output
        wrapped_new = wrap_text(subcommand_output, ctx.obj["wrap_mode"])
        prompted = add_prompt_wrappers(wrapped_new, prompts)
        if len(prompts) == 1:
            before_prompt = prompts[0]
        elif len(prompts) == 2:
            before_prompt = prompts[0]
            after_prompt = prompts[1]

        if position == "append":
            content_output = stdin_data + "\n\n" + wrapped_new
            final_output = stdin_data + "\n\n" + prompted
        else:
            content_output = wrapped_new + "\n\n" + stdin_data
            final_output = prompted + "\n\n" + stdin_data
    else:
        if subcommand_output:
            raw_text = subcommand_output
        elif stdin_data and no_subcmd:
            # no subcommand, just processing stdin
            raw_text = stdin_data
        elif prompt_only and prompts:
            if len(prompts) == 1:
                raw_text = prompts[0]
            else:
                raw_text = f"{prompts[0]}\n\n{prompts[1]}"
        else:
            return

        # normal case: wrap everything and add prompts
        wrapped_text = wrap_text(raw_text, ctx.obj["wrap_mode"])
        content_output = wrapped_text

        if prompt_only:
            if len(prompts) == 1:
                before_prompt = prompts[0]
            elif len(prompts) == 2:
                before_prompt = prompts[0]
                after_prompt = prompts[1]
            content_output = ""
            final_output = wrapped_text
        else:
            if len(prompts) == 0:
                final_output = wrapped_text
            elif len(prompts) == 1:
                if ctx.obj["output_pos"] == "append":
                    after_prompt = prompts[0]
                    final_output = f"{wrapped_text}\n{prompts[0]}"
                else:
                    before_prompt = prompts[0]
                    final_output = f"{prompts[0]}\n{wrapped_text}"
            elif len(prompts) == 2:
                before_prompt = prompts[0]
                after_prompt = prompts[1]
                final_output = add_prompt_wrappers(wrapped_text, prompts)
            else:
                final_output = add_prompt_wrappers(wrapped_text, prompts)

    token_target = ctx.obj.get("token_target", "cl100k_base")

    write_file = ctx.obj["write_file"]
    copy_flag = ctx.obj["copy"]
    count_flag = ctx.obj.get("count_only")
    copy_segments = ctx.obj.get("copy_segments")
    trace_output = ctx.obj.get("trace_output")
    content_token_total = ctx.obj.get("max_tokens_total")
    if max_tokens_budget and content_token_total is None:
        raise click.ClickException(
            "Token budget was set but content totals were missing."
        )

    if max_tokens_budget and content_token_total > max_tokens_budget:
        breakdown = ctx.obj.get("max_tokens_breakdown")
        msg = f"Token budget exceeded: {content_token_total} tokens > {max_tokens_budget} (target {token_target})."
        if breakdown:
            msg = msg + "\n" + breakdown
        raise click.ClickException(msg)

    if write_file:
        token_info = count_tokens(final_output, target=token_target)
        token_count = token_info["count"]
        token_method = token_info["method"]
        with open(write_file, "w", encoding="utf-8") as f:
            f.write(final_output)
        if trace_output:
            click.echo(trace_output)
            click.echo("\n-----\n")
        _echo_result(ctx, f"Wrote {token_count} tokens ({token_method}) to {write_file}")
    elif copy_segments:
        from .utils import build_segment, segment_output

        session = _CopySession(ctx, final_output)
        if staged_copy:
            content_text = raw_text if raw_text else content_output
            segment_format = ctx.obj.get("format", "md")
            segments = segment_output(
                content_text, copy_segments, segment_format, token_target
            )

            stages_present = (
                int(bool(before_prompt))
                + int(bool(segments))
                + int(bool(after_prompt))
            )
            if stages_present == 0:
                click.echo("No content to copy.", err=True)
                return

            def prompt_before(next_label: str) -> None:
                click.echo(f" Press Enter to copy {next_label}...", nl=False)
                session.wait_before(next_label)

            if before_prompt:
                delivery = session.copy(before_prompt, "preprompt")
                if segments or after_prompt:
                    click.echo(f"{delivery.describe('preprompt')}.", nl=False)
                    prompt_before("content")
                else:
                    click.echo(f"{delivery.describe('preprompt')}.")

            for i, (segment_text, _) in enumerate(segments, 1):
                copied_segment = wrap_text(segment_text, ctx.obj["wrap_mode"])
                delivery = session.copy(
                    copied_segment, f"content segment {i}/{len(segments)}"
                )
                tokens = count_tokens(copied_segment, target=token_target)["count"]
                msg = f"({i}/{len(segments)}) " + delivery.describe(
                    f"content segment ({tokens} tokens)"
                )
                if i < len(segments):
                    click.echo(msg + "...", nl=False)
                    session.wait_before(f"content segment {i + 1}/{len(segments)}")
                elif after_prompt:
                    click.echo(msg + ".", nl=False)
                    prompt_before("postprompt")
                else:
                    click.echo(msg + ".")

            if after_prompt:
                delivery = session.copy(after_prompt, "postprompt")
                click.echo(f"{delivery.describe('postprompt')}.")
        else:
            segments = segment_output(
                raw_text, copy_segments, ctx.obj.get("format", "md"), token_target
            )
            if not segments:
                click.echo("No content to copy.", err=True)
                return

            for i, (segment_text, _) in enumerate(segments, 1):
                final_segment = build_segment(
                    segment_text,
                    ctx.obj["wrap_mode"],
                    [] if prompt_only else prompts,
                    ctx.obj["output_pos"],
                    i,
                    len(segments),
                )

                delivery = session.copy(final_segment, f"segment {i}/{len(segments)}")
                segment_info = count_tokens(final_segment, target=token_target)
                tokens = segment_info["count"]
                amount = (
                    f"{tokens} tokens ({segment_info['method']})"
                    if i == 1
                    else f"{tokens} tokens"
                )
                msg = f"({i}/{len(segments)}) {delivery.describe(amount)}"

                if i < len(segments):
                    click.echo(msg + "...", nl=False)
                    session.wait_before(f"segment {i + 1}/{len(segments)}")
                else:
                    click.echo(msg + ".")

            if trace_output:
                click.echo("\n-----\n")
                click.echo(trace_output)
        session.finish()
    elif count_flag:
        token_info = count_tokens(final_output, target=token_target)
        token_count = token_info["count"]
        token_method = token_info["method"]
        if trace_output:
            click.echo(trace_output)
            click.echo("\n-----\n")
        _echo_result(ctx, f"Total: {token_count} tokens ({token_method}).")
    elif copy_flag:
        session = _CopySession(ctx, final_output)
        if staged_copy:
            stages: list[tuple[str, str]] = []
            if before_prompt:
                stages.append(("preprompt", before_prompt))
            if content_output:
                stages.append(("content", content_output))
            if after_prompt:
                stages.append(("postprompt", after_prompt))

            if not stages:
                stages.append(("content", final_output))

            for i, (label, stage_text) in enumerate(stages):
                content_stage_info = None
                if label == "content":
                    content_stage_info = count_tokens(stage_text, target=token_target)
                delivery = session.copy(stage_text, label)
                label_msg = label
                if content_stage_info is not None:
                    label_msg = (
                        f"{label} ({content_stage_info['count']} tokens, "
                        f"{content_stage_info['method']})"
                    )
                if i < len(stages) - 1:
                    next_label = stages[i + 1][0]
                    click.echo(
                        f"{delivery.describe(label_msg)}. Press Enter to copy {next_label}...",
                        nl=False,
                    )
                    session.wait_before(next_label)
                else:
                    click.echo(f"{delivery.describe(label_msg)}.")
            if trace_output:
                click.echo(trace_output)
                click.echo("\n-----\n")
        else:
            token_info = count_tokens(final_output, target=token_target)
            token_count = token_info["count"]
            token_method = token_info["method"]
            delivery = session.copy(final_output, "output")
            if trace_output:
                click.echo(trace_output)
                click.echo("\n-----\n")
            amount = f"{token_count} tokens ({token_method})"
            _echo_result(ctx, f"{delivery.describe(amount)}.")
        session.finish()
    else:
        click.echo(final_output)
        if trace_output:
            click.echo("\n-----\n")
            click.echo(trace_output)


@cli.command("plugins")
@click.argument("plugin_name", required=False)
def plugins_command(plugin_name: str | None = None) -> None:
    """List loaded plugins and their sources."""
    from .plugins.auth import render_installed_plugins, render_plugin_line
    from .plugins.loader import get_loaded_plugins

    plugins = get_loaded_plugins()
    if plugin_name is None:
        for line in render_installed_plugins(plugins):
            click.echo(line)
        return

    plugin = next((loaded for loaded in plugins if loaded.name == plugin_name), None)
    if plugin is None:
        click.echo(f"Plugin '{plugin_name}' is not installed.")
        for line in render_installed_plugins(plugins):
            click.echo(line)
        raise click.exceptions.Exit(1)

    click.echo(render_plugin_line(plugin, plugins))


@cli.command("payload", cls=PluginGroupedCommand)
@click.argument(
    "manifest_path",
    required=False,
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "--inject", is_flag=True, help="Process {cx::...} content injection patterns"
)
@click.option(
    "--trace",
    is_flag=True,
    help="Output an itemized list of files processed.",
)
@click.option(
    "--map",
    "map_components",
    multiple=True,
    help="Render maps only for named components or groups.",
)
@click.option(
    "--exclude",
    multiple=True,
    help="Exclude named components or groups from the manifest output.",
)
@click.option(
    "--cache/--no-cache",
    "use_cache",
    default=True,
    help="Enable/disable URL caching (default: enabled)",
)
@click.option(
    "--refresh",
    "refresh_cache",
    is_flag=True,
    help="Force refresh all cached URLs",
)
@click.option(
    "--refresh-media",
    is_flag=True,
    help="Force refresh cached media conversions",
)
@click.option(
    "--refresh-images",
    is_flag=True,
    help="Force refresh cached image conversions",
)
@click.option(
    "--refresh-videos",
    is_flag=True,
    help="Force refresh cached video conversions",
)
@click.option(
    "--refresh-audio",
    is_flag=True,
    help="Force refresh cached audio conversions",
)
@click.option(
    "--transcribe-refresh",
    is_flag=True,
    help="Force refresh cached audio transcriptions",
)
@click.option(
    "--refresh-all",
    is_flag=True,
    help="Force refresh URL and media caches",
)
@click.option(
    "--cache-ttl",
    type=str,
    help="Cache TTL (e.g., 7d, 24h, 1w)",
)
@_video_frame_options
@click.pass_context
def payload_cmd(
    ctx,
    manifest_path,
    inject,
    trace,
    exclude,
    map_components,
    use_cache,
    refresh_cache,
    refresh_media,
    refresh_images,
    refresh_videos,
    refresh_audio,
    transcribe_refresh,
    refresh_all,
    cache_ttl,
    **extra_params,
):
    """
    Render a context payload from a manifest.
    If no path is given and stdin is piped, read the manifest from stdin.

    Some common non-text formats are converted to text automatically:
    pdf, docx, pptx, xls/xlsx, csv, epub, msg, images (jpg/jpeg/png/webp/gif/heic/avif/tiff),
    audio/video (wav/mp3/m4a/mp4).
    """
    ctx.obj["format"] = "md"  # for segmentation
    token_target = ctx.obj.get("token_target", "cl100k_base")

    parsed_cache_ttl = None
    if cache_ttl is not None:
        from .cache import parse_duration

        try:
            parsed_cache_ttl = parse_duration(cache_ttl)
        except ValueError as exc:
            raise click.BadParameter(str(exc)) from exc

    refresh_cache = refresh_cache or refresh_all
    refresh_media = refresh_media or refresh_all
    refresh_images = refresh_images or refresh_media
    refresh_videos = refresh_videos or refresh_media
    refresh_audio = refresh_audio or transcribe_refresh or refresh_media
    from .runtime import (
        set_refresh_audio,
        set_refresh_cache,
        set_refresh_images,
        set_refresh_videos,
    )

    set_refresh_cache(refresh_cache)
    set_refresh_images(refresh_images)
    set_refresh_videos(refresh_videos)
    set_refresh_audio(refresh_audio)

    from .plugins.cli import collect_plugin_cli_overrides

    command_params = dict(ctx.params)
    command_params.update(extra_params)
    plugin_overrides = _merge_cli_overrides(
        collect_plugin_cli_overrides("payload", command_params, command=ctx.command),
        _video_cli_overrides(command_params),
    )

    def parse_keys(values):
        keys = []
        for value in values:
            for part in value.split(","):
                key = part.strip()
                if key:
                    keys.append(key)
        return keys

    exclude_keys_list = parse_keys(exclude)
    map_keys_list = parse_keys(map_components)
    map_mode = bool(map_keys_list)
    overlap = sorted(set(exclude_keys_list) & set(map_keys_list))
    if overlap:
        names = ", ".join(overlap)
        raise click.BadParameter(
            f"--exclude cannot be combined with --map for: {names}"
        )

    try:
        import yaml

        from .render.trace import format_trace_output
        from .manifest.payload import (
            render_manifest,
            render_manifest_data,
        )
    except ImportError:
        raise click.ClickException("pyyaml is required")

    if manifest_path:
        from .render.markitdown import MarkItDownConversionError

        try:
            result = render_manifest(
                manifest_path,
                inject=inject,
                exclude_keys=exclude_keys_list,
                map_mode=map_mode,
                map_keys=map_keys_list,
                token_target=token_target,
                use_cache=use_cache,
                cache_ttl=parsed_cache_ttl,
                refresh_cache=refresh_cache,
                plugin_overrides=plugin_overrides,
            )
        except (MarkItDownConversionError, ValueError) as exc:
            raise click.ClickException(str(exc)) from exc
        payload_content = result.payload
        input_refs = result.input_refs
        trace_items = result.trace_items
        base_dir = result.base_dir
        skipped_paths = result.skipped_paths
        skip_impact = result.skip_impact
        if trace:
            stdin_data = ctx.obj.get("stdin_data", "")
            trace_output = format_trace_output(
                input_refs,
                trace_items,
                skipped_paths=skipped_paths,
                skip_impact=skip_impact,
                common_prefix=base_dir,
                stdin_data=stdin_data if stdin_data else None,
                injection_traces=None,  # TODO: add injection trace support for payload
                token_target=token_target,
            )
            ctx.obj["trace_output"] = trace_output
        return payload_content

    # only use stdin when no manifest file is provided
    stdin_data = ctx.obj.get("stdin_data", "")
    if not stdin_data:
        click.echo(ctx.get_help())
        ctx.exit(1)

    ctx.obj["stdin_data"] = ""

    raw = stdin_data

    try:
        data = yaml.safe_load(raw)
    except Exception as e:
        raise click.ClickException(f"Invalid YAML on stdin: {e}")

    if not isinstance(data, dict):
        raise click.ClickException(
            "Manifest must be a mapping with 'config' and 'components'"
        )

    try:
        from .render.markitdown import MarkItDownConversionError

        result = render_manifest_data(
            data,
            os.getcwd(),
            inject=inject,
            exclude_keys=exclude_keys_list,
            map_mode=map_mode,
            map_keys=map_keys_list,
            token_target=token_target,
            use_cache=use_cache,
            cache_ttl=parsed_cache_ttl,
            refresh_cache=refresh_cache,
            plugin_overrides=plugin_overrides,
        )
        payload_content = result.payload
        input_refs = result.input_refs
        trace_items = result.trace_items
        base_dir = result.base_dir
        skipped_paths = result.skipped_paths
        skip_impact = result.skip_impact
    except (MarkItDownConversionError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    except Exception as e:
        raise click.ClickException(str(e)) from e

    if trace:
        trace_output = format_trace_output(
            input_refs,
            trace_items,
            skipped_paths=skipped_paths,
            skip_impact=skip_impact,
            common_prefix=base_dir,
            stdin_data=None,
            injection_traces=None,  # TODO: add injection trace support for payload
            token_target=token_target,
        )
        ctx.obj["trace_output"] = trace_output

    return payload_content


def _confirm_on_tty(prompt: str) -> bool | None:
    """Ask on the controlling terminal; None when no answer can be read."""
    try:
        with open("/dev/tty", "r", encoding="utf-8", errors="ignore") as tty_in:
            while True:
                click.echo(prompt, nl=False, err=True)
                response = tty_in.readline()
                if not response:
                    return None
                value = response.strip().lower()
                if value in {"n", "no", ""}:
                    return False
                if value in {"y", "yes"}:
                    return True
    except OSError:
        return None


def _confirm_overwrite(path: str, untracked_count: int = 0) -> bool:
    if untracked_count > 0:
        prompt = (
            f"{path} exists. Replace it and all contents? "
            f"({untracked_count} untracked file{'s' if untracked_count != 1 else ''} "
            f"will also be deleted) [y/N]: "
        )
    else:
        prompt = f"{path} exists. Replace it and all contents? [y/N]: "
    confirmed = _confirm_on_tty(prompt)
    if confirmed is not None:
        return confirmed
    if untracked_count > 0:
        raise click.ClickException(
            f"{path} contains {untracked_count} untracked file{'s' if untracked_count != 1 else ''}. "
            f"Interactive confirmation required."
        )
    raise click.ClickException(f"{path} exists. Use --overwrite to replace it.")


def _echo_context_hydration_statuses(statuses, *, label: str) -> None:
    for status in statuses:
        parts = [f"{label} {status.name}: {status.result}"]
        if status.context_dir:
            parts.append(f"-> {status.context_dir}")
        if status.reason:
            parts.append(f"({status.reason})")
        click.echo(
            " ".join(parts), err=status.result in {"failed", "partial", "skipped"}
        )


def _echo_context_registry(contexts) -> None:
    from rich.console import Console
    from rich.table import Table

    from .manifest.contexts import manifest_source_label, resolved_context_dir

    names = sorted(contexts, key=lambda name: (contexts[name].origin, name))
    click.echo(f"Context registry: total={len(names)}")
    if not names:
        return

    rows = [
        (
            name,
            manifest_source_label(contexts[name]),
            contexts[name].origin,
            ",".join(contexts[name].designations) or "-",
            str(contexts[name].target_dir),
            str(resolved_context_dir(contexts[name]) or "manifest"),
        )
        for name in names
    ]
    headers = ("name", "source", "origin", "designations", "target", "context")
    table_width = max(
        sum(term_len(value) for value in row) + (len(row) - 1) * 4
        for row in [headers, *rows]
    )
    table = Table(
        box=None,
        padding=(0, 2),
        show_edge=False,
        header_style="bold",
    )
    for header in headers:
        table.add_column(header, no_wrap=True, overflow="ignore")
    for row in rows:
        table.add_row(*row)
    Console(width=max(240, table_width + 80)).print(table)


def _echo_context_registry_json(contexts, statuses=None) -> None:
    from .manifest.contexts import manifest_source_label, resolved_context_dir

    status_by_name = {entry["name"]: entry for entry in statuses or []}
    payload = []
    for name in sorted(contexts, key=lambda name: (contexts[name].origin, name)):
        entry = {
            "name": name,
            "source": manifest_source_label(contexts[name]),
            "origin": contexts[name].origin,
            "designations": list(contexts[name].designations),
            "target": str(contexts[name].target_dir),
            "contextDir": (
                str(resolved_context_dir(contexts[name]))
                if resolved_context_dir(contexts[name]) is not None
                else None
            ),
        }
        context_status = status_by_name.get(name)
        if context_status is not None:
            entry.update(
                hydrated=context_status.get("hydrated"),
                hydration=context_status.get("hydration"),
                cache_age_seconds=context_status.get("cache_age_seconds"),
                state=context_status.get("state"),
                detail=context_status.get("detail"),
                drift=context_status.get("drift"),
            )
        payload.append(entry)
    click.echo(json.dumps(payload, indent=2))


def _context_hydrate_overrides(
    ctx,
    *,
    context_dir,
    access,
    path_strategy,
    agents_filenames,
    agents_prompt,
    omit_meta,
    copy_files,
    use_cache,
    refresh_cache,
    refresh_media,
    refresh_images,
    refresh_videos,
    refresh_audio,
    transcribe_refresh,
    refresh_all,
    cache_ttl,
    embedded_resolution,
    extra_params,
):
    from .plugins.cli import collect_plugin_cli_overrides

    from .manifest.hydrate import HydrateOverrides

    parsed_cache_ttl = None
    if cache_ttl is not None:
        from .cache import parse_duration

        try:
            parsed_cache_ttl = parse_duration(cache_ttl)
        except ValueError as exc:
            raise click.BadParameter(str(exc)) from exc

    refresh_cache = refresh_cache or refresh_all
    refresh_media = refresh_media or refresh_all
    refresh_images = refresh_images or refresh_media
    refresh_videos = refresh_videos or refresh_media
    refresh_audio = refresh_audio or transcribe_refresh or refresh_media
    from .runtime import (
        set_refresh_audio,
        set_refresh_cache,
        set_refresh_images,
        set_refresh_videos,
    )

    set_refresh_cache(refresh_cache)
    set_refresh_images(refresh_images)
    set_refresh_videos(refresh_videos)
    set_refresh_audio(refresh_audio)
    command_params = dict(ctx.params)
    command_params.update(extra_params)
    plugin_overrides = _merge_cli_overrides(
        collect_plugin_cli_overrides("hydrate", command_params, command=ctx.command),
        _video_cli_overrides(command_params),
    )

    prompt_value = agents_prompt
    if prompt_value is not None and not prompt_value.strip():
        raise click.BadParameter("--agents-prompt cannot be empty")

    return HydrateOverrides(
        context_dir=context_dir,
        access=access.lower() if access else None,
        path_strategy=path_strategy.lower() if path_strategy else None,
        agents_prompt=prompt_value,
        agents_filenames=tuple(agents_filenames),
        omit_meta=omit_meta,
        copy=copy_files,
        use_cache=use_cache,
        cache_ttl=parsed_cache_ttl,
        refresh_cache=refresh_cache,
        plugin_overrides=plugin_overrides,
        embedded_resolution=embedded_resolution,
    )


def _complete_context_names(ctx, param, incomplete):
    try:
        from .manifest.contexts import load_context_registry

        with redirect_stderr(io.StringIO()):
            contexts = load_context_registry(ctx.params.get("registry"))
    except Exception:
        return []

    selected = set(ctx.params.get("names") or ())
    items = []
    for name, context in sorted(
        contexts.items(),
        key=lambda item: (item[1].origin, item[0]),
    ):
        if name in selected or not name.startswith(incomplete):
            continue
        items.append(
            CompletionItem(name, help=f"{context.origin} {context.target_dir}")
        )
    return items


@cli.group("contexts")
def contexts_cmd() -> None:
    """Work with registered context manifests."""


@contexts_cmd.command("list")
@click.option(
    "--registry",
    type=click.Path(exists=True, dir_okay=False),
    help="Context registry path (default: XDG contextualize/contexts.json).",
)
@click.option(
    "--status",
    "status_path",
    type=click.Path(dir_okay=False),
    help="Context hydration status path (default: XDG contextualize/contexts/status.json).",
)
@click.option(
    "--json", "json_output", is_flag=True, help="Print machine-readable JSON."
)
def contexts_list_cmd(registry, status_path, json_output) -> None:
    """List registered contexts. --json includes each context's hydration
    state, cache age, and drift alongside its registry entry."""
    from .manifest.contexts import load_context_registry

    try:
        contexts = load_context_registry(registry)
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    if json_output:
        from .serve.core import status as query_status

        statuses = query_status(
            None, registry_path=registry, status_path=status_path, cwd=os.getcwd()
        ).get("contexts", [])
        _echo_context_registry_json(contexts, statuses)
    else:
        _echo_context_registry(contexts)


@contexts_cmd.command("status")
@click.option(
    "--status",
    "status_path",
    type=click.Path(dir_okay=False),
    help="Context status path (default: XDG contextualize/contexts/status.json).",
)
def contexts_status_cmd(status_path) -> None:
    """Print the latest context hydration status."""
    import json
    from pathlib import Path

    from .manifest.contexts import default_context_status_path

    path = (
        Path(status_path).expanduser() if status_path else default_context_status_path()
    )
    try:
        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except OSError as exc:
        raise click.ClickException(str(exc)) from exc
    contexts = payload.get("contexts") if isinstance(payload, dict) else None
    if not isinstance(contexts, dict):
        raise click.ClickException("Context status must contain a 'contexts' mapping")
    run = payload.get("run") if isinstance(payload, dict) else None
    if isinstance(run, dict):
        state = run.get("state", "unknown")
        pid = run.get("pid")
        if state == "running" and isinstance(pid, int):
            try:
                os.kill(pid, 0)
            except OSError:
                state = "stale"
        completed = run.get("completed_count", 0)
        selected = run.get("selected_count", 0)
        current = run.get("current_context")
        line = f"run: {state} completed={completed}/{selected}"
        if current:
            line += f" current={current}"
        click.echo(line, err=state in {"interrupted", "stale"})
    for name in sorted(contexts):
        status = contexts[name]
        result = (
            status.get("result", "unknown") if isinstance(status, dict) else "unknown"
        )
        reason = status.get("reason") if isinstance(status, dict) else None
        target_dir = status.get("target_dir") if isinstance(status, dict) else None
        parts = [f"context {name}: {result}"]
        if target_dir:
            parts.append(f"at {target_dir}")
        if reason:
            parts.append(f"({reason})")
        click.echo(" ".join(parts), err=result in {"failed", "partial", "skipped"})


@contexts_cmd.command("compile")
@click.argument("names", nargs=-1, type=str, shell_complete=_complete_context_names)
@click.option(
    "--registry",
    type=click.Path(exists=True, dir_okay=False),
    help="Context registry path (default: XDG contextualize/contexts.json).",
)
@click.option(
    "--manifest",
    "manifest_path",
    type=click.Path(exists=True, dir_okay=False),
    help="Compile one file-backed manifest instead of the registry.",
)
@click.option("--name", "context_name", help="Context name for --manifest.")
@click.option("--pretty", is_flag=True, help="Indent the machine-readable JSON.")
def contexts_compile_cmd(names, registry, manifest_path, context_name, pretty) -> None:
    """Compile authored manifests into versioned edition JSON."""
    import json

    from .manifest.edition import (
        AUTHORED_EDITION_SCHEMA_VERSION,
        compile_authored_manifest,
        compile_authored_registry,
    )
    from .manifest.quote_resolver import LocalVoiceQuoteResolver

    if manifest_path and (registry or names):
        raise click.UsageError(
            "--manifest cannot be combined with --registry or context names"
        )
    if context_name and not manifest_path:
        raise click.UsageError("--name requires --manifest")
    try:
        with LocalVoiceQuoteResolver() as quote_resolver:
            if manifest_path:
                payload = compile_authored_manifest(
                    manifest_path,
                    context_name=context_name,
                    quote_resolver=quote_resolver,
                ).to_dict()
            else:
                editions = compile_authored_registry(
                    registry,
                    names=names or None,
                    quote_resolver=quote_resolver,
                )
                payload = {
                    "schemaVersion": AUTHORED_EDITION_SCHEMA_VERSION,
                    "editions": [edition.to_dict() for edition in editions],
                }
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2 if pretty else None,
            sort_keys=pretty,
        )
    )


@contexts_cmd.command("hydrate", cls=PluginGroupedCommand)
@click.argument("names", nargs=-1, type=str, shell_complete=_complete_context_names)
@click.option(
    "--all",
    "hydrate_all",
    is_flag=True,
    help="Hydrate every registered context.",
)
@click.option(
    "--registry",
    type=click.Path(exists=True, dir_okay=False),
    help="Context registry path (default: XDG contextualize/contexts.json).",
)
@click.option(
    "--status",
    "status_path",
    type=click.Path(dir_okay=False),
    help="Status JSON path (default: XDG contextualize/contexts/status.json).",
)
@click.option(
    "--strict",
    is_flag=True,
    help="Exit non-zero when any context fails.",
)
@click.option(
    "--quiet",
    is_flag=True,
    help="Suppress hydrate progress output.",
)
@click.option(
    "--dir",
    "context_dir",
    type=click.Path(),
    help="Override manifest context root directory.",
)
@click.option(
    "--access",
    type=click.Choice(["read-only", "writable"], case_sensitive=False),
    help="Override context folder access mode.",
)
@click.option(
    "--path-strategy",
    type=click.Choice(["on-disk", "by-component"], case_sensitive=False),
    help="Override path layout strategy.",
)
@click.option(
    "--agents-filename",
    "agents_filenames",
    multiple=True,
    help="Filename to write agent prompt content.",
)
@click.option(
    "--agents-prompt",
    "agents_prompt",
    type=str,
    help="Agent prompt content.",
)
@click.option(
    "--omit-meta",
    is_flag=True,
    help="Omit manifest and index metadata.",
)
@click.option(
    "--copy",
    "copy_files",
    is_flag=True,
    help="Copy files instead of symlinking.",
)
@click.option(
    "--cache/--no-cache",
    "use_cache",
    default=None,
    help="Enable/disable URL caching (default: enabled).",
)
@click.option(
    "--refresh",
    "refresh_cache",
    is_flag=True,
    help="Force refresh all cached URLs.",
)
@click.option(
    "--refresh-media",
    is_flag=True,
    help="Force refresh cached media conversions.",
)
@click.option(
    "--refresh-images",
    is_flag=True,
    help="Force refresh cached image conversions.",
)
@click.option(
    "--refresh-videos",
    is_flag=True,
    help="Force refresh cached video conversions.",
)
@click.option(
    "--refresh-audio",
    is_flag=True,
    help="Force refresh cached audio conversions.",
)
@click.option(
    "--transcribe-refresh",
    is_flag=True,
    help="Force refresh cached audio transcriptions.",
)
@click.option(
    "--refresh-all",
    is_flag=True,
    help="Force refresh URL and media caches.",
)
@click.option(
    "--cache-ttl",
    type=str,
    help="Cache TTL (e.g., 7d, 24h, 1w). Overrides manifest config.",
)
@click.option(
    "--embedded-resolution/--no-embedded-resolution",
    default=None,
    help="Resolve embedded plugin targets attached to collected items.",
)
@_video_frame_options
@click.pass_context
def contexts_hydrate_cmd(
    ctx,
    names,
    hydrate_all,
    registry,
    status_path,
    strict,
    quiet,
    context_dir,
    access,
    path_strategy,
    agents_filenames,
    agents_prompt,
    omit_meta,
    copy_files,
    use_cache,
    refresh_cache,
    refresh_media,
    refresh_images,
    refresh_videos,
    refresh_audio,
    transcribe_refresh,
    refresh_all,
    cache_ttl,
    embedded_resolution,
    **extra_params,
):
    """Hydrate named registered contexts, or every context with --all."""
    _use_default_hydrate_progress(ctx, quiet=quiet)
    used_options = _collect_used_global_option_labels(
        ctx,
        only_names=HYDRATE_IGNORED_GLOBAL_OPTION_NAMES,
    )
    if used_options:
        click.echo(f"ignoring global options [{', '.join(used_options)}]", err=True)

    from .manifest.contexts import hydrate_contexts

    overrides = _context_hydrate_overrides(
        ctx,
        context_dir=context_dir,
        access=access,
        path_strategy=path_strategy,
        agents_filenames=agents_filenames,
        agents_prompt=agents_prompt,
        omit_meta=omit_meta,
        copy_files=copy_files,
        use_cache=use_cache,
        refresh_cache=refresh_cache,
        refresh_media=refresh_media,
        refresh_images=refresh_images,
        refresh_videos=refresh_videos,
        refresh_audio=refresh_audio,
        transcribe_refresh=transcribe_refresh,
        refresh_all=refresh_all,
        cache_ttl=cache_ttl,
        embedded_resolution=embedded_resolution,
        extra_params=extra_params,
    )
    try:
        statuses = hydrate_contexts(
            list(names),
            registry_path=registry,
            status_path=status_path,
            overrides=overrides,
            all_contexts=hydrate_all,
        )
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    failed = [status for status in statuses if status.result in {"failed", "partial"}]
    _echo_context_hydration_statuses(statuses, label="context")
    if strict and failed:
        raise click.ClickException(f"{len(failed)} context(s) failed or partial")
    return None


@cli.command("hydrate", cls=PluginGroupedCommand)
@click.argument("paths", nargs=-1, type=str, shell_complete=_complete_paths)
@click.option(
    "--dir",
    "context_dir",
    type=click.Path(),
    help="Context root directory (default: .context)",
)
@click.option(
    "--access",
    type=click.Choice(["read-only", "writable"], case_sensitive=False),
    help="Context folder access mode (default: writable)",
)
@click.option(
    "--path-strategy",
    type=click.Choice(["on-disk", "by-component"], case_sensitive=False),
    help="Path layout strategy (default: on-disk)",
)
@click.option(
    "--agents-filename",
    "agents_filenames",
    multiple=True,
    help="Filename to write agent prompt content (repeat, default: AGENTS.md with --agents-prompt)",
)
@click.option(
    "--agents-prompt",
    "agents_prompt",
    type=str,
    help="Agent prompt content (default: none)",
)
@click.option(
    "--omit-meta",
    is_flag=True,
    help="Omit manifest and index metadata (default: false)",
)
@click.option(
    "--overwrite",
    is_flag=True,
    help="Overwrite existing context directory without prompting (default: false)",
)
@click.option(
    "--copy",
    "copy_files",
    is_flag=True,
    help="Copy files instead of symlinking (default: symlink)",
)
@click.option(
    "--cache/--no-cache",
    "use_cache",
    default=None,
    help="Enable/disable URL caching (default: enabled)",
)
@click.option(
    "--refresh",
    "refresh_cache",
    is_flag=True,
    help="Force refresh all cached URLs",
)
@click.option(
    "--refresh-media",
    is_flag=True,
    help="Force refresh cached media conversions",
)
@click.option(
    "--refresh-images",
    is_flag=True,
    help="Force refresh cached image conversions",
)
@click.option(
    "--refresh-videos",
    is_flag=True,
    help="Force refresh cached video conversions",
)
@click.option(
    "--refresh-audio",
    is_flag=True,
    help="Force refresh cached audio conversions",
)
@click.option(
    "--transcribe-refresh",
    is_flag=True,
    help="Force refresh cached audio transcriptions",
)
@click.option(
    "--refresh-all",
    is_flag=True,
    help="Force refresh URL and media caches",
)
@click.option(
    "--cache-ttl",
    type=str,
    help="Cache TTL (e.g., 7d, 24h, 1w). Overrides manifest config.",
)
@click.option(
    "--embedded-resolution/--no-embedded-resolution",
    default=None,
    help="Resolve embedded plugin targets attached to collected items.",
)
@click.option(
    "--trace",
    is_flag=True,
    help="Output an itemized list of files prepared for hydration.",
)
@click.option(
    "--quiet",
    is_flag=True,
    help="Suppress hydrate progress output.",
)
@_video_frame_options
@click.pass_context
def hydrate_cmd(
    ctx,
    paths,
    context_dir,
    access,
    path_strategy,
    agents_filenames,
    agents_prompt,
    omit_meta,
    overwrite,
    copy_files,
    use_cache,
    refresh_cache,
    refresh_media,
    refresh_images,
    refresh_videos,
    refresh_audio,
    transcribe_refresh,
    refresh_all,
    cache_ttl,
    embedded_resolution,
    trace,
    quiet,
    **extra_params,
):
    """
    Materialize targets or a YAML manifest into a context folder.

    Accepts file paths, directories, URLs, ATProto refs (`at://` and `bsky.app`),
    Are.na channels, Discord URLs, SoundCloud URLs/URNs, YouTube URLs, or a single
    YAML manifest file.
    """
    _use_default_hydrate_progress(ctx, quiet=quiet)
    used_options = _collect_used_global_option_labels(
        ctx,
        only_names=HYDRATE_IGNORED_GLOBAL_OPTION_NAMES,
    )
    if used_options:
        click.echo(f"ignoring global options [{', '.join(used_options)}]", err=True)

    from .plugins.cli import collect_plugin_cli_overrides

    from .manifest.hydrate import (
        HydrateOverrides,
        apply_hydration_plan,
        clear_context_dir,
        find_replaced_files,
        find_untracked_files,
        plan_matches_existing,
    )

    parsed_cache_ttl = None
    token_target = ctx.obj.get("token_target", "cl100k_base")
    if cache_ttl is not None:
        from .cache import parse_duration

        try:
            parsed_cache_ttl = parse_duration(cache_ttl)
        except ValueError as exc:
            raise click.BadParameter(str(exc)) from exc

    refresh_cache = refresh_cache or refresh_all
    refresh_media = refresh_media or refresh_all
    refresh_images = refresh_images or refresh_media
    refresh_videos = refresh_videos or refresh_media
    refresh_audio = refresh_audio or transcribe_refresh or refresh_media
    from .runtime import (
        set_refresh_audio,
        set_refresh_cache,
        set_refresh_images,
        set_refresh_videos,
    )

    set_refresh_cache(refresh_cache)
    set_refresh_images(refresh_images)
    set_refresh_videos(refresh_videos)
    set_refresh_audio(refresh_audio)
    command_params = dict(ctx.params)
    command_params.update(extra_params)
    plugin_overrides = _merge_cli_overrides(
        collect_plugin_cli_overrides("hydrate", command_params, command=ctx.command),
        _video_cli_overrides(command_params),
    )

    prompt_value = agents_prompt
    if prompt_value is not None and not prompt_value.strip():
        raise click.BadParameter("--agents-prompt cannot be empty")

    access_value = access.lower() if access else None
    path_strategy_value = path_strategy.lower() if path_strategy else None
    overrides = HydrateOverrides(
        context_dir=context_dir,
        access=access_value,
        path_strategy=path_strategy_value,
        agents_prompt=prompt_value,
        agents_filenames=tuple(agents_filenames),
        omit_meta=omit_meta,
        copy=copy_files,
        use_cache=use_cache,
        cache_ttl=parsed_cache_ttl,
        refresh_cache=refresh_cache,
        plugin_overrides=plugin_overrides,
        embedded_resolution=embedded_resolution,
    )

    manifest_path = None
    inline_targets: list[str] = []

    if len(paths) == 1:
        candidate = os.path.expanduser(paths[0])
        if os.path.isfile(candidate):
            from .manifest.source import path_contains_manifest

            if candidate.endswith((".yaml", ".yml", ".nix")) or path_contains_manifest(
                candidate
            ):
                manifest_path = candidate
        if manifest_path is None:
            inline_targets = list(paths)
    elif paths:
        inline_targets = list(paths)

    if not inline_targets and not manifest_path:
        stdin_binary_path = ctx.obj.get("stdin_binary_path")
        if stdin_binary_path:
            inline_targets = [stdin_binary_path]

    if inline_targets:
        from pathlib import Path

        from .manifest.hydrate import build_inline_hydration_plan

        resolved_dir = Path(context_dir or ".context").resolve()
        try:
            plan = build_inline_hydration_plan(
                inline_targets,
                context_dir=resolved_dir,
                access=(access or "writable").lower(),
                copy=copy_files,
                use_cache=use_cache if use_cache is not None else True,
                cache_ttl=parsed_cache_ttl,
                refresh_cache=refresh_cache,
                plugin_overrides=plugin_overrides,
                embedded_resolution=bool(embedded_resolution),
            )
        except (ValueError, FileNotFoundError) as exc:
            raise click.ClickException(str(exc)) from exc
    else:
        try:
            import yaml
        except ImportError:
            raise click.ClickException("pyyaml is required")

        from .manifest.hydrate import build_hydration_plan, build_hydration_plan_data

        cwd = os.getcwd()
        data = None
        if not manifest_path:
            stdin_data = ctx.obj.get("stdin_data", "")
            if not stdin_data:
                click.echo(ctx.get_help())
                ctx.exit(1)

            ctx.obj["stdin_data"] = ""
            try:
                data = yaml.safe_load(stdin_data)
            except Exception as exc:
                raise click.ClickException(f"Invalid YAML on stdin: {exc}")
            if not isinstance(data, dict):
                raise click.ClickException(
                    "Manifest must be a mapping with 'config' and 'components'"
                )

        try:
            if manifest_path:
                plan = build_hydration_plan(
                    manifest_path,
                    overrides=overrides,
                    cwd=cwd,
                )
            else:
                plan = build_hydration_plan_data(
                    data,
                    manifest_cwd=cwd,
                    overrides=overrides,
                    cwd=cwd,
                )
        except (ValueError, FileNotFoundError) as exc:
            raise click.ClickException(str(exc)) from exc

    if inline_targets and plan.context_dir.exists():
        try:
            replaced_files = find_replaced_files(plan)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc

        if replaced_files and not overwrite:
            click.echo("The following will be replaced:", err=True)
            for path in replaced_files:
                click.echo(f"  {path}", err=True)
            confirmed = _confirm_on_tty("Continue? [y/N]: ")
            if confirmed is None:
                raise click.ClickException(
                    "Existing files would be replaced. Use --overwrite to replace them."
                )
            if not confirmed:
                ctx.exit(1)

        for path in replaced_files:
            path.unlink()
    elif plan.context_dir.exists():
        if plan_matches_existing(plan):
            if trace:
                from .render.trace import (
                    compute_input_token_details,
                    format_trace_output,
                )

                trace_refs = _hydrate_trace_refs(plan, read_from_dest=False)

                _, token_details = compute_input_token_details(
                    trace_refs, token_target=token_target
                )
                trace_output = format_trace_output(
                    trace_refs,
                    [],
                    common_prefix=str(plan.context_dir),
                    token_target=token_target,
                    input_token_details=token_details,
                    sort_inputs_by_tokens=True,
                )
                if trace_output:
                    click.echo(trace_output)
                    click.echo("\n-----\n")
            click.echo(f"{plan.context_dir} is already up to date.")
            return None
        untracked = find_untracked_files(plan.context_dir)
        untracked_count = len(untracked)
        if not (overwrite and untracked_count == 0):
            if not _confirm_overwrite(str(plan.context_dir), untracked_count):
                ctx.exit(1)
        try:
            clear_context_dir(plan.context_dir)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc

    result = apply_hydration_plan(plan)
    if trace:
        from .render.trace import compute_input_token_details, format_trace_output

        trace_refs = _hydrate_trace_refs(plan, read_from_dest=True)

        _, token_details = compute_input_token_details(
            trace_refs, token_target=token_target
        )
        trace_output = format_trace_output(
            trace_refs,
            [],
            common_prefix=str(plan.context_dir),
            token_target=token_target,
            input_token_details=token_details,
            sort_inputs_by_tokens=True,
        )
        if trace_output:
            click.echo(trace_output)
            click.echo("\n-----\n")
    click.echo(f"Hydrated {result.file_count} files into {result.context_dir}")
    return None


@cli.command("cat", cls=PluginGroupedCommand)
@click.argument("paths", nargs=-1, type=str, shell_complete=_complete_paths)
@click.option("--ignore", multiple=True, help="File(s) to ignore")
@click.option("-f", "--format", default="md", help="Output format (md/xml/shell/raw)")
@click.option(
    "-l",
    "--label",
    default="relative",
    help="Label style for references (relative/name/ext)",
)
@click.option(
    "--tokens",
    "annotate_tokens",
    is_flag=True,
    help="Annotate each label with a token count for its content.",
)
@click.option("--git-pull", is_flag=True, help="Pull cached git repos")
@click.option("--git-reclone", is_flag=True, help="Reclone cached git repos")
@click.option(
    "--inject", is_flag=True, help="Process {cx::...} content injection patterns"
)
@click.option(
    "--max-tokens",
    type=int,
    default=None,
    help="Fail if gathered paths exceed this token budget (prints a sorted token breakdown).",
)
@click.option(
    "--link-depth",
    type=int,
    default=0,
    help="Follow Markdown links this many levels deep.",
)
@click.option(
    "--link-skip",
    multiple=True,
    help="Paths to skip when resolving Markdown links. Can be specified multiple times.",
)
@click.option(
    "--embedded-resolution/--no-embedded-resolution",
    default=False,
    help="Resolve embedded plugin targets attached to collected items.",
)
@click.option(
    "--trace",
    is_flag=True,
    help="Show paths crawled during execution.",
)
@click.option(
    "--list",
    "list_mode",
    is_flag=True,
    help="List refs that git targets or plugins expose without reading content.",
)
@click.option(
    "--rev",
    type=str,
    default=None,
    help="Read local file/directory content from a git revision (e.g., HEAD).",
)
@click.option(
    "--link-scope",
    type=click.Choice(["first", "all"], case_sensitive=False),
    default="all",
    help="Resolve links starting from only the first input ('first') or all inputs ('all').",
)
@click.option(
    "--cache/--no-cache",
    "use_cache",
    default=True,
    help="Enable/disable URL caching (default: enabled)",
)
@click.option(
    "--refresh",
    "refresh_cache",
    is_flag=True,
    help="Force refresh cached URLs and update cached git refs",
)
@click.option(
    "--refresh-media",
    is_flag=True,
    help="Force refresh cached media conversions",
)
@click.option(
    "--refresh-images",
    is_flag=True,
    help="Force refresh cached image conversions",
)
@click.option(
    "--refresh-videos",
    is_flag=True,
    help="Force refresh cached video conversions",
)
@click.option(
    "--refresh-audio",
    is_flag=True,
    help="Force refresh cached audio conversions",
)
@click.option(
    "--transcribe-refresh",
    is_flag=True,
    help="Force refresh cached audio transcriptions",
)
@click.option(
    "--refresh-all",
    is_flag=True,
    help="Force refresh URL and media caches",
)
@click.option(
    "--cache-ttl",
    type=str,
    help="Cache TTL (e.g., 7d, 24h, 1w)",
)
@click.option(
    "--cache-only",
    is_flag=True,
    help="Only use already-cached content; skip anything not yet cached.",
)
@click.option(
    "--skip-media",
    is_flag=True,
    help="Skip processing of images and video files.",
)
@click.option(
    "--around",
    type=int,
    default=None,
    help="Include N lines of authored adjacency (manifest source/comments) around each context selector.",
)
@click.option(
    "--registry",
    "selector_registry",
    type=click.Path(exists=True, dir_okay=False),
    help="Context registry path for name:component.member selectors (default: XDG contextualize/contexts.json).",
)
@click.option(
    "--json", "json_output", is_flag=True, help="Print machine-readable JSON."
)
@_video_frame_options
@click.pass_context
def cat_cmd(
    ctx,
    paths,
    ignore,
    format,
    label,
    annotate_tokens,
    git_pull,
    git_reclone,
    inject,
    max_tokens,
    link_depth,
    link_scope,
    link_skip,
    embedded_resolution,
    trace,
    list_mode,
    rev,
    use_cache,
    refresh_cache,
    refresh_media,
    refresh_images,
    refresh_videos,
    refresh_audio,
    transcribe_refresh,
    refresh_all,
    cache_ttl,
    cache_only,
    skip_media,
    around,
    selector_registry,
    json_output,
    **extra_params,
):
    """
    Prepare and concatenate file references (raw).

    Some common non-text formats are converted to text automatically:
    pdf, docx, pptx, xls/xlsx, csv, epub, msg, images (jpg/jpeg/png/webp/gif/heic/avif/tiff),
    audio/video (wav/mp3/m4a/mp4).
    """
    token_target = ctx.obj.get("token_target", "cl100k_base")
    if max_tokens is not None and max_tokens <= 0:
        raise click.BadParameter("--max-tokens must be greater than 0")
    ctx.obj["max_tokens"] = max_tokens

    parsed_cache_ttl = None
    if cache_ttl is not None:
        from .cache import parse_duration

        try:
            parsed_cache_ttl = parse_duration(cache_ttl)
        except ValueError as exc:
            raise click.BadParameter(str(exc)) from exc

    refresh_cache = refresh_cache or refresh_all
    refresh_media = refresh_media or refresh_all
    refresh_images = refresh_images or refresh_media
    refresh_videos = refresh_videos or refresh_media
    refresh_audio = refresh_audio or transcribe_refresh or refresh_media
    from .runtime import (
        set_cache_only,
        set_refresh_audio,
        set_refresh_cache,
        set_refresh_images,
        set_refresh_videos,
        set_skip_media,
    )

    set_refresh_cache(refresh_cache)
    set_refresh_images(refresh_images)
    set_refresh_videos(refresh_videos)
    set_refresh_audio(refresh_audio)
    set_cache_only(cache_only)
    set_skip_media(skip_media)

    stdin_data = ctx.obj.get("stdin_data", "")
    if len(paths) == 1 and paths[0] == "-":
        paths = ()
    if not paths:
        stdin_binary_path = ctx.obj.get("stdin_binary_path")
        if stdin_binary_path:
            paths = (stdin_binary_path,)
        else:
            stdin_urls = _extract_stdin_urls(stdin_data)
            if stdin_urls:
                paths = stdin_urls
            else:
                click.echo(ctx.get_help())
                ctx.exit()

    ctx.obj["format"] = format  # for segmentation
    _use_default_cat_progress(ctx, trace=trace, json_output=json_output)

    from pathlib import Path

    from .plugins.cli import collect_plugin_cli_overrides
    from .references import (
        concat_refs,
        create_file_references,
        split_path_and_symbols,
    )

    command_params = dict(ctx.params)
    command_params.update(extra_params)
    plugin_overrides = _merge_cli_overrides(
        collect_plugin_cli_overrides("cat", command_params, command=ctx.command),
        _video_cli_overrides(command_params),
    )

    injection_trace_items = [] if inject and trace else None
    ignored_files = []
    ignored_folders = {}

    def add_file_refs(paths_list, *, text_only=False, binary_policy="error"):
        from .render.markitdown import MarkItDownConversionError

        try:
            result = create_file_references(
                paths_list,
                ignore,
                format,
                label,
                include_token_count=annotate_tokens,
                token_target=token_target,
                inject=inject,
                depth=5,
                trace_collector=injection_trace_items,
                use_cache=use_cache,
                cache_ttl=parsed_cache_ttl,
                refresh_cache=refresh_cache,
                plugin_overrides=plugin_overrides,
                embedded_resolution=embedded_resolution,
                text_only=text_only,
                binary_policy=binary_policy,
            )
        except (MarkItDownConversionError, ValueError) as exc:
            raise click.ClickException(str(exc)) from exc
        refs.extend(result["refs"])
        ignored_files.extend(result.get("ignored_files", []))
        ignored_folders.update(result.get("ignored_folders", {}))

    refs = []
    effective_git_pull = git_pull or refresh_cache
    use_rev = bool(rev)
    repo_root = None
    ignore_spec = None
    from .utils import brace_expand

    if use_rev:
        from pathspec import PathSpec

        from .git.rev import (
            GitRevFileReference,
            discover_repo_root,
            list_files_at_rev,
            read_file_at_rev,
        )

        try:
            repo_root = discover_repo_root(paths, cwd=os.getcwd())
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
        if not repo_root:
            raise click.ClickException("--rev requires running inside a git repository")
        patterns = [".gitignore", ".git/", "__pycache__/", "__init__.py"]
        if ignore:
            for pat in ignore:
                if "{" in pat and "}" in pat:
                    patterns.extend(brace_expand(pat))
                else:
                    patterns.append(pat)
        ignore_spec = PathSpec.from_lines("gitwildmatch", patterns)

    expanded_all_paths = []
    for p in paths:
        if "{" in p and "}" in p:
            expanded_all_paths.extend(brace_expand(p))
        else:
            expanded_all_paths.append(p)

    selector_cat_results: list[dict] = []
    selector_mark_blocks: list[str] = []
    if any(":" in p for p in expanded_all_paths):
        from .serve.core import cat_selector as _cat_selector
        from .serve.core import draw_substance as _draw_substance

        def _selector_state_exit(p: str, selector_result: dict) -> None:
            if json_output:
                click.echo(
                    json.dumps(
                        {"content": None, "selectors": selector_cat_results}, indent=2
                    )
                )
                ctx.exit(1)
            from .serve.render import STATE_LABELS

            state = selector_result["state"]
            label = STATE_LABELS.get(state, state)
            detail = selector_result.get("detail") or state
            lines = [f"{p}: [{label}] {detail}"]
            lines.extend(
                f"-> {step}" for step in selector_result.get("next_steps") or []
            )
            raise click.ClickException("\n".join(lines))

        spliced_paths = []
        for p in expanded_all_paths:
            if ":" not in p:
                spliced_paths.append(p)
                continue
            selector_result = _cat_selector(
                p, around=around, registry_path=selector_registry, cwd=os.getcwd()
            )
            if (
                selector_result["state"] == "not-found"
                and selector_result["origin"]["kind"] == "unknown"
            ):
                spliced_paths.append(p)
                continue
            selector_cat_results.append(selector_result)
            if selector_result["state"] != "ok":
                _selector_state_exit(p, selector_result)
            if selector_result.get("mark") is not None:
                drawn = _draw_substance(selector_result)
                selector_cat_results[-1] = drawn
                if drawn["state"] != "ok":
                    _selector_state_exit(p, drawn)
                selector_mark_blocks.append(drawn["content"])
                continue
            spliced_paths.extend(selector_result["specs"])
        expanded_all_paths = spliced_paths

    def render_listing_targets(targets: list[str]) -> str:
        if not targets:
            return "No targets matched."
        return "\n".join(f"- `{target}`" for target in targets)

    def add_listing_targets(targets: list[str], refs_to_add: list[str]) -> None:
        for ref in refs_to_add:
            if ref not in targets:
                targets.append(ref)

    if list_mode:
        if use_rev:
            raise click.ClickException("--list does not support --rev")
        from .git.cache import ensure_repo
        from .git.listing import list_git_target_refs
        from .git.target import parse_git_target
        from .plugins.resolve import list_plugin_targets

        listing_targets: list[str] = []
        listing_envelopes: list[dict] = []
        unsupported: list[str] = []
        for p in expanded_all_paths:
            tgt = parse_git_target(p)
            if tgt:
                repo_dir = ensure_repo(
                    tgt,
                    pull=effective_git_pull,
                    reclone=git_reclone,
                )
                git_items = list_git_target_refs(tgt, repo_dir)
                add_listing_targets(listing_targets, [item.target for item in git_items])
                listing_envelopes.append(
                    {
                        "source": p,
                        "provider": "git",
                        "targets": [
                            {"target": item.target, "label": item.path}
                            for item in git_items
                        ],
                        "summary": {"targetCount": len(git_items)},
                        "pagination": None,
                        "metadata": {},
                        "capabilities": {"listTargets": True},
                    }
                )
                continue

            plugin_result = list_plugin_targets(p, overrides=plugin_overrides)
            if plugin_result.supported:
                add_listing_targets(
                    listing_targets,
                    [item["target"] for item in plugin_result.items],
                )
                listing_envelopes.append(
                    {
                        "source": p,
                        "provider": plugin_result.plugin_name,
                        "targets": list(plugin_result.items),
                        "summary": plugin_result.summary,
                        "pagination": plugin_result.pagination,
                        "metadata": plugin_result.metadata,
                        "capabilities": plugin_result.capabilities,
                    }
                )
                continue
            if plugin_result.matched and plugin_result.plugin_name:
                raise click.ClickException(
                    f"Plugin '{plugin_result.plugin_name}' does not support listing targets: {p}"
                )
            unsupported.append(p)

        if unsupported:
            raise click.ClickException(
                "Listing is only supported for git targets and plugins with list_targets: "
                + ", ".join(unsupported)
            )
        rendered_listing = render_listing_targets(listing_targets)
        if json_output:
            click.echo(
                json.dumps(
                    {
                        "content": rendered_listing,
                        "selectors": selector_cat_results,
                        "listings": listing_envelopes,
                    },
                    indent=2,
                )
            )
            ctx.exit()
        return rendered_listing

    for p in expanded_all_paths:
        if p.startswith("http://") or p.startswith("https://"):
            from .git.cache import ensure_repo, expand_git_paths
            from .git.target import github_blob_to_raw_url, parse_git_target

            tgt = parse_git_target(p)
            if tgt:
                repo_dir = ensure_repo(
                    tgt,
                    pull=effective_git_pull,
                    reclone=git_reclone,
                )
                expanded_paths = (
                    [str(Path(item)) for item in expand_git_paths(repo_dir, tgt.path)]
                    if tgt.path
                    else [str(Path(repo_dir))]
                )
                for path in expanded_paths:
                    add_file_refs([path], text_only=True, binary_policy="placeholder")
                continue
            raw_url = github_blob_to_raw_url(p)
            if raw_url:
                add_file_refs([raw_url])
            else:
                add_file_refs([p])
        elif use_rev:
            base_path, symbols = split_path_and_symbols(p)
            try:
                spec_rel = os.path.expanduser(base_path)
                if os.path.isabs(spec_rel) or spec_rel.startswith(".."):
                    spec_rel = os.path.relpath(os.path.abspath(spec_rel), repo_root)
                rel_files = list_files_at_rev(repo_root, rev, [spec_rel])
            except Exception as e:
                raise click.ClickException(str(e))
            for relf in rel_files:
                if ignore_spec and ignore_spec.match_file(relf):
                    continue
                ranges = None
                if symbols:
                    text_at_rev = read_file_at_rev(repo_root, rev, relf)
                    try:
                        from .render.map import find_symbol_ranges

                        match_map = find_symbol_ranges(relf, symbols, text=text_at_rev)
                    except Exception:
                        match_map = {}
                    matched = [s for s in symbols if s in match_map]
                    if not matched:
                        click.echo(
                            f"Warning: symbol(s) not found in {relf}@{rev}: {', '.join(symbols)}",
                            err=True,
                        )
                        continue
                    ranges = [match_map[s] for s in matched]
                    symbols = matched

                refs.append(
                    GitRevFileReference(
                        repo_root=repo_root,
                        rev=rev,
                        rel_path=relf,
                        format=format,
                        label=label,
                        include_token_count=annotate_tokens,
                        token_target=token_target,
                        ranges=ranges,
                        symbols=symbols,
                    )
                )
        elif os.path.exists(p):
            add_file_refs([p])
        else:
            from .git.cache import ensure_repo, expand_git_paths
            from .git.target import parse_git_target

            tgt = parse_git_target(p)
            if tgt:
                repo_dir = ensure_repo(
                    tgt,
                    pull=effective_git_pull,
                    reclone=git_reclone,
                )
                expanded_paths = (
                    [str(Path(item)) for item in expand_git_paths(repo_dir, tgt.path)]
                    if tgt.path
                    else [str(Path(repo_dir))]
                )
                for path in expanded_paths:
                    add_file_refs([path], text_only=True, binary_policy="placeholder")
            else:
                add_file_refs([p])

    skipped_paths = [os.path.abspath(p) for p in link_skip] if link_skip else []
    trace_items = []
    skip_impact = {}

    input_refs = [
        r
        for r in refs
        if (getattr(r, "path", None) or getattr(r, "url", None))
        and (
            getattr(r, "file_content", None) is not None
            or getattr(r, "original_file_content", None) is not None
        )
    ]

    if link_depth > 0 and not use_rev:
        from .render.links import add_markdown_link_refs
        from .render.markitdown import MarkItDownConversionError

        try:
            refs[:], trace_items, skip_impact = add_markdown_link_refs(
                refs,
                link_depth=link_depth,
                scope=link_scope,
                format_=format,
                label=label,
                token_target=token_target,
                inject=inject,
                link_skip=link_skip,
                include_token_count=annotate_tokens,
                plugin_overrides=plugin_overrides,
            )
        except (MarkItDownConversionError, ValueError) as exc:
            raise click.ClickException(str(exc)) from exc

    token_details = None
    breakdown = None
    max_tokens_budget = ctx.obj.get("max_tokens")
    need_token_details = bool(max_tokens_budget) or trace
    if need_token_details:
        from .render.trace import compute_input_token_details, format_trace_output

        budget_refs = []
        for ref in refs:
            path = getattr(ref, "path", None) or getattr(ref, "url", None)
            if not path:
                continue

            if getattr(ref, "file_content", None) is None and hasattr(ref, "output"):
                try:
                    _ = ref.output
                except Exception:
                    pass

            if (
                getattr(ref, "file_content", None) is None
                and getattr(ref, "original_file_content", None) is None
            ):
                continue

            budget_refs.append(ref)

        total_tokens, token_details = compute_input_token_details(
            budget_refs, token_target=token_target
        )

        if max_tokens_budget:
            breakdown = format_trace_output(
                budget_refs,
                [],
                common_prefix=None,
                stdin_data=None,
                token_target=token_target,
                input_token_details=token_details,
                sort_inputs_by_tokens=True,
            )
            ctx.obj["max_tokens_breakdown"] = breakdown
            ctx.obj["max_tokens_details"] = token_details
            ctx.obj["max_tokens_refs"] = budget_refs
            ctx.obj["max_tokens_total"] = total_tokens
            if total_tokens > max_tokens_budget:
                raise click.ClickException(
                    f"Token budget exceeded: {total_tokens} tokens > {max_tokens_budget} (target {token_target}).\n{breakdown}"
                )

    result = concat_refs(refs)

    if selector_mark_blocks:
        blocks = "\n\n".join(block.rstrip("\n") for block in selector_mark_blocks)
        result = f"{result}\n\n{blocks}" if result else blocks

    if trace:
        from .render.trace import format_trace_output

        stdin_data = ctx.obj.get("stdin_data", "")
        trace_output = format_trace_output(
            input_refs,
            trace_items,
            skipped_paths,
            skip_impact,
            common_prefix=None,
            stdin_data=stdin_data if stdin_data else None,
            injection_traces=injection_trace_items,
            ignored_files=ignored_files,
            ignored_folders=ignored_folders,
            token_target=token_target,
            input_token_details=token_details,
            sort_inputs_by_tokens=bool(max_tokens_budget),
        )
        ctx.obj["trace_output"] = trace_output

    if selector_cat_results and around is not None:
        from .serve.render import render_cat_adjacency

        adjacency_blocks = [
            block
            for r in selector_cat_results
            if (block := render_cat_adjacency(r)) is not None
        ]
        if adjacency_blocks:
            result = result + "\n\n" + "\n\n".join(adjacency_blocks)

    if json_output:
        click.echo(
            json.dumps({"content": result, "selectors": selector_cat_results}, indent=2)
        )
        ctx.exit()

    return result


def _emit_serve_result(ctx, result, json_output: bool, render) -> None:
    if json_output:
        click.echo(json.dumps(result, indent=2))
    else:
        click.echo(render(result))
    if result.get("state") in _SERVE_STATE_EXIT_NONZERO:
        ctx.exit(1)


@cli.command("show")
@click.argument("selector", required=False)
@click.option(
    "--depth", type=int, default=None, help="Limit nested group expansion to N levels."
)
@click.option(
    "--registry",
    type=click.Path(exists=True, dir_okay=False),
    help="Context registry path (default: XDG contextualize/contexts.json).",
)
@click.option(
    "--json", "json_output", is_flag=True, help="Print machine-readable JSON."
)
@click.pass_context
def show_cmd(ctx, selector, depth, registry, json_output) -> None:
    """Render a context/manifest as authored: components, groups, and sets
    in order, comments as marginalia, disabled members visibly off."""
    if not selector:
        click.echo(ctx.get_help())
        ctx.exit()

    from .serve.core import show as query_show
    from .serve.render import render_show

    result = query_show(selector, depth=depth, registry_path=registry, cwd=os.getcwd())
    _emit_serve_result(ctx, result, json_output, render_show)


@cli.command("links")
@click.argument("selector", required=False)
@click.option("--in", "direction_in", is_flag=True, help="Show who cites this context.")
@click.option(
    "--out", "direction_out", is_flag=True, help="Show what this context cites."
)
@click.option(
    "--registry",
    type=click.Path(exists=True, dir_okay=False),
    help="Context registry path (default: XDG contextualize/contexts.json).",
)
@click.option(
    "--json", "json_output", is_flag=True, help="Print machine-readable JSON."
)
@click.pass_context
def links_cmd(
    ctx, selector, direction_in, direction_out, registry, json_output
) -> None:
    """The connective tissue between contexts: who cites this one (--in)
    and what it cites (--out). Both directions by default."""
    if not selector:
        click.echo(ctx.get_help())
        ctx.exit()

    if direction_in and direction_out:
        direction = "both"
    elif direction_in:
        direction = "in"
    elif direction_out:
        direction = "out"
    else:
        direction = "both"

    from .serve.core import links as query_links
    from .serve.render import render_links

    result = query_links(
        selector, direction=direction, registry_path=registry, cwd=os.getcwd()
    )
    _emit_serve_result(ctx, result, json_output, render_links)


@cli.command("status")
@click.argument("selector", required=False)
@click.option(
    "--registry",
    type=click.Path(exists=True, dir_okay=False),
    help="Context registry path (default: XDG contextualize/contexts.json).",
)
@click.option(
    "--status",
    "status_path",
    type=click.Path(dir_okay=False),
    help="Context hydration status path (default: XDG contextualize/contexts/status.json).",
)
@click.option(
    "--cwd",
    "cwd_scope",
    type=click.Path(file_okay=False),
    help="Scope registry-wide status to contexts whose target contains this directory.",
)
@click.option(
    "--json", "json_output", is_flag=True, help="Print machine-readable JSON."
)
@click.pass_context
def status_cmd(ctx, selector, registry, status_path, cwd_scope, json_output) -> None:
    """Freshness and drift, per context or registry-wide: hydration state,
    cache age, per-source resolution, and how the composition has drifted
    from its territory. --cwd narrows the registry-wide view to contexts
    whose target contains it."""
    from .serve.core import status as query_status
    from .serve.render import render_status

    result = query_status(
        selector,
        registry_path=registry,
        status_path=status_path,
        cwd=os.getcwd(),
        cwd_scope=cwd_scope,
    )
    _emit_serve_result(ctx, result, json_output, render_status)


@cli.command("paste")
@click.option(
    "--count",
    "-n",
    type=int,
    default=1,
    show_default=True,
    help="Number of clipboard captures to collect.",
)
@click.option(
    "-f",
    "--format",
    "format_hint",
    type=click.Choice(["md", "xml", "shell", "raw"], case_sensitive=False),
    default="md",
    help="Output format for clipboard entries (md/xml/shell/raw).",
)
@click.option(
    "--tokens",
    "annotate_tokens",
    is_flag=True,
    help="Annotate each captured label with a token count for its content.",
)
@click.pass_context
def paste_cmd(ctx, count, format_hint, annotate_tokens):
    """
    Capture clipboard contents in stages.
    """
    if count < 1:
        raise click.BadParameter("--count must be at least 1")

    ctx.obj["format"] = format_hint
    token_target = ctx.obj.get("token_target", "cl100k_base")

    from .utils import wait_for_enter

    def wait_for_stage_signal():
        try:
            import termios
            import tty

            fd = os.open("/dev/tty", os.O_RDONLY)
        except OSError:
            return "confirm" if wait_for_enter() else "interrupt"

        old_settings = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            key = os.read(fd, 1)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
            os.close(fd)

        if key in (b"\r", b"\n"):
            return "confirm"
        if key == b"\x1b":
            return "undo"
        if key in (b"\x03", b"\x04"):
            return "interrupt"
        return "confirm"

    captured_segments = []
    idx = 1
    while idx <= count:
        prompt = (
            f"[{idx}/{count}] Press Enter after copying the next chunk..."
            if count > 1
            else "Press Enter once your clipboard is ready..."
        )
        click.echo(prompt + " ", nl=False)
        signal = wait_for_stage_signal()
        click.echo()

        if signal == "interrupt":
            click.echo("Clipboard capture interrupted.", err=True)
            ctx.exit(1)

        if signal == "undo":
            if captured_segments:
                captured_segments.pop()
                if idx > 1:
                    idx -= 1
                click.echo("Previous capture removed. Please copy again for this slot.")
            else:
                click.echo("No capture to undo.")
            click.echo()
            continue

        try:
            clipboard_text = paste_from_clipboard()
        except Exception as exc:
            raise click.ClickException(f"Unable to read from clipboard: {exc}") from exc

        label = "paste" if count == 1 else f"paste #{idx}"
        content_token_count = None
        if annotate_tokens:
            content_token_count = count_tokens(
                clipboard_text or "", target=token_target
            )["count"]
        processed = process_text(
            clipboard_text or "",
            format=format_hint,
            label=label,
            token_target=token_target,
            token_count=content_token_count,
            include_token_count=annotate_tokens,
        )
        captured_segments.append(processed)

        token_info = count_tokens(processed, target=token_target)
        token_count = token_info["count"]
        token_method = token_info["method"]
        prefix = f"[{idx}/{count}] " if count > 1 else ""
        click.echo(f"{prefix}Captured {token_count} tokens ({token_method}).")
        click.echo()

        idx += 1

    return "\n\n".join(captured_segments)


@cli.command("map")
@click.argument("paths", nargs=-1, type=str, shell_complete=_complete_paths)
@click.option(
    "-t",
    "--max-tokens",
    type=int,
    default=10000,
    help="Maximum tokens for the repo map",
)
@click.option("--ignore", multiple=True, help="File(s) to ignore")
@click.option(
    "-f",
    "--format",
    type=click.Choice(["raw", "shell", "md", "xml"], case_sensitive=False),
    default="raw",
    help="Output format for the repo map (raw/shell/md/xml)",
)
@click.option(
    "--tokens",
    "annotate_tokens",
    is_flag=True,
    help="Annotate each file label with a token count for its map snippet.",
)
@click.option("--git-pull", is_flag=True, help="Pull cached git repos")
@click.option("--git-reclone", is_flag=True, help="Reclone cached git repos")
@click.option(
    "--rev",
    type=str,
    default=None,
    help="Generate the map from a git revision (e.g., HEAD)",
)
@click.pass_context
def map_cmd(
    ctx, paths, max_tokens, ignore, format, annotate_tokens, git_pull, git_reclone, rev
):
    """
    Generate a repository map.
    """
    if not paths:
        click.echo(ctx.get_help())
        ctx.exit()

    if max_tokens is not None and max_tokens <= 0:
        raise click.BadParameter("--max-tokens must be greater than 0")

    ctx.obj["format"] = format  # for segmentation

    from pathlib import Path

    from .render.map import (
        generate_repo_map_data,
        generate_repo_map_data_from_git,
    )
    from .git.cache import ensure_repo, expand_git_paths
    from .git.target import parse_git_target

    token_target = ctx.obj.get("token_target", "cl100k_base")

    if rev:
        from .git.rev import discover_repo_root

        try:
            repo_root = discover_repo_root(paths, cwd=os.getcwd())
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
        if not repo_root:
            raise click.ClickException("--rev requires running inside a git repository")
        # Treat provided paths as path specs relative to repo root if not absolute
        expanded: list[str] = []
        for p in paths:
            expanded_path = os.path.expanduser(p)
            if os.path.isabs(expanded_path) or expanded_path.startswith(".."):
                expanded.append(
                    os.path.relpath(os.path.abspath(expanded_path), repo_root)
                )
            else:
                expanded.append(expanded_path)
        internal_format = "raw" if format in {"md", "xml"} else format
        result = generate_repo_map_data_from_git(
            repo_root,
            expanded,
            rev,
            max_tokens,
            internal_format,
            ignore,
            annotate_tokens=annotate_tokens,
            token_target=token_target,
        )
    else:
        expanded: list[str] = []
        for p in paths:
            if os.path.exists(p):
                expanded.append(p)
                continue

            tgt = parse_git_target(p)
            if tgt:
                repo_dir = ensure_repo(tgt, pull=git_pull, reclone=git_reclone)
                if tgt.path:
                    for item in expand_git_paths(repo_dir, tgt.path):
                        expanded.append(str(Path(item)))
                else:
                    expanded.append(str(Path(repo_dir)))
            else:
                expanded.append(p)

        internal_format = "raw" if format in {"md", "xml"} else format
        result = generate_repo_map_data(
            expanded,
            max_tokens,
            internal_format,
            ignore,
            annotate_tokens=annotate_tokens,
            token_target=token_target,
        )
    if "error" in result:
        return result["error"]
    repo_map = result["repo_map"]
    if format in {"md", "xml"}:
        from .render.text import process_text

        label = " ".join(paths)
        repo_map = process_text(
            repo_map,
            format=format,
            label=label,
            xml_tag="map" if format == "xml" else None,
            token_target=token_target,
            include_token_count=annotate_tokens,
        )
    return repo_map


@cli.command("shell")
@click.argument("commands", nargs=-1, required=False)
@click.option(
    "-f",
    "--format",
    default="shell",
    help="Output format (md/xml/shell/raw). Defaults to shell.",
)
@click.option(
    "--capture-stderr/--no-capture-stderr",
    default=True,
    help="Capture stderr along with stdout. Defaults to True.",
)
@click.option(
    "--shell",
    "shell_executable",
    default=None,
    help="Shell executable for running commands (defaults to $SHELL).",
)
@click.pass_context
def shell_cmd(ctx, commands, format, capture_stderr, shell_executable):
    """
    Run arbitrary shell commands (returns raw combined output).
    """
    if not commands:
        click.echo(ctx.get_help())
        ctx.exit()
    ctx.obj["format"] = format  # for segmentation
    from .references import create_command_references

    refs_data = create_command_references(
        commands=commands,
        format=format,
        capture_stderr=capture_stderr,
        shell_executable=shell_executable,
    )
    return refs_data["concatenated"]


def main():
    cli(prog_name="contextualize")


if __name__ == "__main__":
    main()
