import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Union

TOKEN_CACHE_ROOT = Path(
    os.environ.get(
        "CONTEXTUALIZE_TOKEN_CACHE",
        os.path.expanduser("~/.local/share/contextualize/cache/tokens/v1"),
    )
)
TOKEN_CACHE_VERSION = 1
DEFAULT_TOKEN_CACHE_MAX_ENTRIES = 100_000
DEFAULT_TOKEN_CACHE_MAX_BYTES = 64 * 1024 * 1024
_PARALLEL_TOKEN_THRESHOLD = 131_072
_TTOK_RS_MAX_CHARS = 524_288
_TTOK_RS_ENCODINGS = frozenset(
    {
        "o200k_base",
        "cl100k_base",
        "p50k_base",
        "p50k_edit",
        "r50k_base",
        "gpt2",
    }
)


def get_config_path(custom_path=None):
    if custom_path:
        return custom_path
    xdg_config_home = os.environ.get("XDG_CONFIG_HOME", os.path.expanduser("~/.config"))
    return os.path.join(xdg_config_home, "contextualize", "config.yaml")


def read_config(custom_path=None):
    import yaml

    config_path = get_config_path(custom_path)
    try:
        with open(config_path, "r", encoding="utf-8") as file:
            return yaml.safe_load(file)
    except FileNotFoundError:
        return {}


def wrap_text(content: str, wrap_mode: str, filename: str | None = None) -> str:
    """
    Wrap the given content according to wrap_mode ('xml' or 'md').
    If wrap_mode is None or empty string, return content unmodified.
    For 'md' mode, filename can be included in the code fence.
    """
    if not wrap_mode:
        return content

    if wrap_mode == "xml":
        return f"<paste>\n{content}\n</paste>"

    if wrap_mode in ("md", "markdown"):
        from .render.formats import md_fence

        fence = md_fence(content, scan_any=True, extend_short=False)

        fence_header = fence + (filename if filename else "")

        return f"{fence_header}\n{content}\n{fence}"

    return content


def add_prompt_wrappers(content, prompts):
    """
    If no prompt strings are provided, return content unchanged.
    If one prompt string is provided, prepend it (without an extra blank line).
    If two prompt strings are provided, prepend the first and append the second,
    with a single blank line separating the appended prompt.
    """
    if not prompts:
        return content
    if len(prompts) == 1:
        return f"{prompts[0]}\n{content}"
    else:
        return f"{prompts[0]}\n{content}\n\n{prompts[1]}"


def merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges, key=lambda r: r[0]):
        if not merged:
            merged.append((start, end))
            continue
        prev_start, prev_end = merged[-1]
        if start <= prev_end + 1:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def extract_ranges(text: str, ranges: list[tuple[int, int]]) -> str:
    lines = text.split("\n")
    snippets = []
    for start, end in merge_ranges(ranges):
        start_idx = max(0, start - 1)
        end_idx = min(len(lines), end)
        snippets.append("\n".join(lines[start_idx:end_idx]))
    return "\n...\n".join(snippets)


def segment_output(text, max_tokens, format_hint, token_target="cl100k_base"):
    """Split text into segments without breaking files."""
    if format_hint == "xml":
        pattern = r"<(?:file|map)\b[^>]*>.*?</(?:file|map)>"
        files = re.findall(pattern, text, re.DOTALL)
        remaining = re.sub(pattern, "|||FILE|||", text, flags=re.DOTALL)
        parts = remaining.split("|||FILE|||")
        result = []
        for i, part in enumerate(parts):
            if part.strip():
                result.append(part)
            if i < len(files):
                result.append(files[i])
        files = result
    elif format_hint in ("md", "markdown", "raw"):
        pattern = r"(^```[^\n]*\n.*?\n```$)"
        files = re.split(pattern, text, flags=re.MULTILINE | re.DOTALL)
        files = [f for f in files if f.strip()]
    elif format_hint == "shell":
        files = re.split(r"(?=^❯ )", text, flags=re.MULTILINE)
        files = [f for f in files if f.strip()]
    else:
        files = text.split("\n\n")

    segments = []
    current = []
    current_tokens = 0

    for file_content in files:
        tokens = count_tokens(file_content, target=token_target)["count"]

        if tokens > max_tokens:
            if current:
                segments.append(("\n\n".join(current), current_tokens))
                current, current_tokens = [], 0
            segments.append((file_content, tokens))
        elif current_tokens + tokens + (100 if current else 0) > max_tokens:
            if current:
                segments.append(("\n\n".join(current), current_tokens))
            current, current_tokens = [file_content], tokens
        else:
            current.append(file_content)
            current_tokens += tokens + (100 if len(current) > 1 else 0)

    if current:
        segments.append(("\n\n".join(current), current_tokens))

    return segments


def wait_for_enter():
    """Wait for Enter key press, return False if interrupted."""
    try:
        with open("/dev/tty", "r") as tty:
            tty.readline()
        return True

    except (KeyboardInterrupt, EOFError, OSError):
        return False


def build_segment(text, wrap_mode, prompts, output_pos, index, total):
    """Build a segment with appropriate wrapping and prompts."""
    wrapped = wrap_text(text, wrap_mode)

    if not prompts:
        return wrapped

    is_first = index == 1
    is_last = index == total

    if len(prompts) == 1:
        if output_pos == "append" and is_last:
            return f"{wrapped}\n{prompts[0]}"
        elif output_pos != "append" and is_first:
            return f"{prompts[0]}\n{wrapped}"
    elif len(prompts) == 2:
        prefix = f"{prompts[0]}\n" if is_first else ""
        suffix = f"\n\n{prompts[1]}" if is_last else ""
        return f"{prefix}{wrapped}{suffix}"

    return wrapped


def _split_brace_options(s: str) -> list[str]:
    """Split brace options on semicolons (if present) or commas, handling nested braces."""
    delimiter = ";" if ";" in s else ","

    opts = []
    buf = ""
    depth = 0
    for ch in s:
        if ch == delimiter and depth == 0:
            opts.append(buf)
            buf = ""
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        buf += ch
    opts.append(buf)
    return opts


def brace_expand(pattern: str) -> list[str]:
    """Expand shell-style brace patterns like {a,b,c} into multiple strings."""
    m = re.search(r"\{", pattern)
    if not m:
        return [pattern]
    start = m.start()
    depth = 0
    end = start
    for i in range(start, len(pattern)):
        if pattern[i] == "{":
            depth += 1
        elif pattern[i] == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    inside = pattern[start + 1 : end]
    rest = pattern[end + 1 :]
    prefix = pattern[:start]
    out = []
    for opt in _split_brace_options(inside):
        for expanded in brace_expand(opt + rest):
            out.append(prefix + expanded)
    return out


@lru_cache(maxsize=16)
def _get_tiktoken_encoding(
    encoding_str: Optional[str] = "cl100k_base",
    model_str: Optional[str] = None,
):
    import tiktoken

    if encoding_str:
        try:
            return tiktoken.get_encoding(encoding_str)
        except ValueError:
            try:
                return tiktoken.encoding_for_model(encoding_str)
            except KeyError:
                raise ValueError(f"Unknown encoding {encoding_str}") from None
    if model_str:
        return tiktoken.encoding_for_model(model_str)
    raise ValueError("Must provide an encoding_str or a model_str")


def _split_safe_token_chunks(text: str, num_chunks: int) -> list[str]:
    n = len(text)
    if num_chunks <= 1 or n < _PARALLEL_TOKEN_THRESHOLD:
        return [text]
    step = n // num_chunks
    chunks: list[str] = []
    start = 0
    for index in range(1, num_chunks):
        target = index * step
        if target <= start:
            continue
        pos = text.find("\n", target)
        while pos != -1 and pos + 1 < n:
            if pos > start:
                prev = text[pos - 1]
                nxt = text[pos + 1]
                if (
                    prev.isascii()
                    and not prev.isspace()
                    and nxt.isascii()
                    and nxt.isalnum()
                ):
                    chunks.append(text[start : pos + 1])
                    start = pos + 1
                    break
            pos = text.find("\n", pos + 1)
    if start < n:
        chunks.append(text[start:])
    return chunks


def _ttok_rs_disabled() -> bool:
    raw = (os.environ.get("CONTEXTUALIZE_DISABLE_TTOK_RS") or "").strip().lower()
    return raw in {"1", "true", "yes"}


def _find_ttok_rs() -> str | None:
    if _ttok_rs_disabled():
        return None
    return shutil.which("ttok-rs")


def _count_tokens_with_ttok_rs(text: str, encoding_name: str) -> int | None:
    if encoding_name not in _TTOK_RS_ENCODINGS or "<|" in text:
        return None
    binary = _find_ttok_rs()
    if not binary:
        return None
    try:
        completed = subprocess.run(
            [binary, "-e", encoding_name],
            input=text.encode("utf-8"),
            capture_output=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    try:
        return int(completed.stdout.decode("utf-8").strip())
    except (UnicodeDecodeError, ValueError):
        return None


def _count_tiktoken_fast(
    text: str,
    encoding_str: str = "cl100k_base",
) -> Dict[str, Union[int, str]]:
    if not text and encoding_str in _TTOK_RS_ENCODINGS:
        return {"count": 0, "method": encoding_str}

    if (
        "tiktoken" not in sys.modules
        and len(text) <= _TTOK_RS_MAX_CHARS
        and encoding_str in _TTOK_RS_ENCODINGS
        and "<|" not in text
    ):
        fast_count = _count_tokens_with_ttok_rs(text, encoding_str)
        if fast_count is not None:
            return {"count": fast_count, "method": encoding_str}

    try:
        encoding = _get_tiktoken_encoding(encoding_str=encoding_str)
    except Exception:
        fallback_count = _count_tokens_with_ttok_rs(text, encoding_str)
        if fallback_count is not None:
            return {"count": fallback_count, "method": encoding_str}
        raise

    if len(text) >= _PARALLEL_TOKEN_THRESHOLD:
        workers = min(8, os.cpu_count() or 1)
        chunks = _split_safe_token_chunks(text, workers)
        if len(chunks) > 1:
            token_lists = encoding.encode_ordinary_batch(
                chunks, num_threads=len(chunks)
            )
            return {
                "count": sum(len(tokens) for tokens in token_lists),
                "method": encoding.name,
            }

    return {
        "count": len(encoding.encode_ordinary(text)),
        "method": encoding.name,
    }


def call_tiktoken(
    text: str,
    encoding_str: Optional[str] = "cl100k_base",
    model_str: Optional[str] = None,
):
    """
    Count the number of tokens in the provided string with tiktoken.

    If `encoding_str` is None but `model_str` is provided, detect the encoding for that model.
    """
    encoding = _get_tiktoken_encoding(encoding_str=encoding_str, model_str=model_str)
    tokens = encoding.encode_ordinary(text)
    return {"tokens": tokens, "count": len(tokens), "encoding": encoding.name}


def _token_cache_enabled() -> bool:
    raw = (os.environ.get("CONTEXTUALIZE_DISABLE_TOKEN_CACHE") or "").strip().lower()
    return raw not in {"1", "true", "yes"}


def _token_cache_key(text: str, target: str) -> str:
    hasher = hashlib.sha256()
    hasher.update(target.encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(text.encode("utf-8"))
    return hasher.hexdigest()


def _token_cache_path(cache_key: str) -> Path:
    return TOKEN_CACHE_ROOT / cache_key[:2] / f"{cache_key}.json"


def _token_sqlite_cache():
    from .cache.sqlite_cache import SqliteLruCache, _parse_positive_int_env

    return SqliteLruCache(
        TOKEN_CACHE_ROOT / "token_cache.sqlite3",
        max_entries=_parse_positive_int_env(
            "CONTEXTUALIZE_TOKEN_CACHE_MAX_ENTRIES",
            DEFAULT_TOKEN_CACHE_MAX_ENTRIES,
        ),
        max_bytes=_parse_positive_int_env(
            "CONTEXTUALIZE_TOKEN_CACHE_MAX_BYTES",
            DEFAULT_TOKEN_CACHE_MAX_BYTES,
        ),
    )


def _decode_token_cache_payload(
    raw: bytes,
) -> Dict[str, Union[int, str]] | None:
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("cache_version") != TOKEN_CACHE_VERSION:
        return None
    count = data.get("count")
    method = data.get("method")
    if isinstance(count, bool) or not isinstance(count, int) or not isinstance(method, str):
        return None
    return {"count": count, "method": method}


def _read_legacy_token_cache(cache_key: str) -> Dict[str, Union[int, str]] | None:
    path = _token_cache_path(cache_key)
    if not path.exists():
        return None
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    return _decode_token_cache_payload(raw)


def _read_token_cache(cache_key: str) -> Dict[str, Union[int, str]] | None:
    cache = _token_sqlite_cache()
    record = cache.get(cache_key)
    if record is not None:
        decoded = _decode_token_cache_payload(record[0])
        if decoded is not None:
            return decoded

    legacy = _read_legacy_token_cache(cache_key)
    if legacy is not None:
        _write_token_cache(cache_key, int(legacy["count"]), str(legacy["method"]))
        return legacy
    return None


def _write_token_cache(cache_key: str, count: int, method: str) -> None:
    payload = json.dumps(
        {
            "cache_version": TOKEN_CACHE_VERSION,
            "count": count,
            "method": method,
        },
        separators=(",", ":"),
    ).encode("utf-8")
    _token_sqlite_cache().put(cache_key, payload)


def count_tokens(text: str, target: str = "cl100k_base") -> Dict[str, Union[int, str]]:
    """
    Count tokens using either Anthropic's API or tiktoken, based on the 'target'.

    If the target string includes 'claude' and ANTHROPIC_API_KEY is set, attempt
    Anthropic's token counting. Otherwise, fall back to tiktoken.
    """
    cache_key = None
    if _token_cache_enabled():
        cache_key = _token_cache_key(text, target)
        cached = _read_token_cache(cache_key)
        if cached is not None:
            return cached

    anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY")

    if "claude" in target.lower() and anthropic_api_key:
        try:
            import anthropic

            client = anthropic.Anthropic(api_key=anthropic_api_key)
            response = client.beta.messages.count_tokens(
                betas=["token-counting-2024-11-01"],
                model=target,
                messages=[{"role": "user", "content": text}],
            )
            result = {"count": response.input_tokens, "method": f"anthropic-{target}"}
            if cache_key is not None:
                _write_token_cache(cache_key, result["count"], result["method"])
            return result
        except Exception as e:
            print(f"Error using Anthropic API: {str(e)}. Falling back to tiktoken.")

    encoding_str = target if "claude" not in target.lower() else "cl100k_base"
    output = _count_tiktoken_fast(text, encoding_str=encoding_str)
    if cache_key is not None:
        _write_token_cache(cache_key, int(output["count"]), str(output["method"]))
    return output
