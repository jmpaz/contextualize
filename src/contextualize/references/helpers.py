from __future__ import annotations

import codecs
import os
import re
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Mapping, Protocol, TYPE_CHECKING, runtime_checkable
from urllib.parse import unquote, urlparse

if TYPE_CHECKING:
    from ..git.target import GitTarget


@runtime_checkable
class Reference(Protocol):
    label: str

    def read(self) -> str: ...
    def exists(self) -> bool: ...
    def token_count(self, encoding: str = "cl100k_base") -> int: ...


def split_path_and_symbols(raw_path: str) -> tuple[str, list[str]]:
    if ":" not in raw_path:
        return raw_path, []
    base, _, suffix = raw_path.partition(":")
    symbols = [part.strip() for part in suffix.split(",") if part.strip()]
    return base or raw_path, symbols


_SPEC_OPTION_RE = re.compile(r'(filename|params|root|wrap)=(?:"([^"]*)"|([^"]*))')
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
_URL_PREFIXES = ("http://", "https://")
_SOUNDCLOUD_URN_RE = re.compile(
    r"^soundcloud:(tracks|playlists|users):[^/\s?#]+$",
    flags=re.IGNORECASE,
)
_BARE_EXTERNAL_PREFIX_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+_-]*:")
RAW_PREFIX = "raw:"


def is_http_url(value: str) -> bool:
    if value.startswith(RAW_PREFIX):
        value = value[len(RAW_PREFIX) :]
    return value.startswith(_URL_PREFIXES)


def parse_compound_duration(
    raw: str,
    *,
    unit_seconds: Mapping[str, int],
    allow_plain_seconds: bool = True,
) -> timedelta | None:
    value = raw.strip().lower()
    if not value:
        return None
    if allow_plain_seconds and value.isdigit():
        return timedelta(seconds=int(value))
    if not unit_seconds:
        return None

    units = sorted(unit_seconds.keys(), key=len, reverse=True)
    units_pattern = "|".join(re.escape(unit) for unit in units)
    token_re = re.compile(rf"(\d+)\s*({units_pattern})")

    cursor = 0
    total_seconds = 0
    matched_any = False
    while cursor < len(value):
        while cursor < len(value) and value[cursor].isspace():
            cursor += 1
        if cursor >= len(value):
            break
        match = token_re.match(value, cursor)
        if match is None:
            return None
        matched_any = True
        amount = int(match.group(1))
        unit = match.group(2)
        total_seconds += amount * int(unit_seconds[unit])
        cursor = match.end()
    if not matched_any:
        return None
    return timedelta(seconds=total_seconds)


def parse_timestamp_or_duration(
    value: str, *, now: datetime | None = None
) -> datetime | None:
    cleaned = value.strip()
    if not cleaned:
        return None
    if cleaned.isdigit():
        try:
            ts = int(cleaned)
        except ValueError:
            return None
        try:
            return datetime.fromtimestamp(ts, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    try:
        parsed = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except ValueError:
        pass

    parsed_duration = parse_compound_duration(
        cleaned,
        unit_seconds={
            "y": 365 * 24 * 60 * 60,
            "w": 7 * 24 * 60 * 60,
            "d": 24 * 60 * 60,
            "h": 60 * 60,
            "m": 60,
            "s": 1,
        },
        allow_plain_seconds=False,
    )
    if parsed_duration is None:
        return None
    anchor = now if now is not None else datetime.now(timezone.utc)
    if anchor.tzinfo is None:
        anchor = anchor.replace(tzinfo=timezone.utc)
    else:
        anchor = anchor.astimezone(timezone.utc)
    return anchor - parsed_duration


def parse_timestamp_or_duration_value(
    value: object, *, now: datetime | None = None
) -> datetime | None:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, date):
        return datetime.combine(value, time.min, tzinfo=timezone.utc)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return datetime.fromtimestamp(value, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str):
        return parse_timestamp_or_duration(value, now=now)
    return None


def parse_target_spec(spec: str) -> dict[str, str | None]:
    parts = spec.split("::")
    opts: dict[str, str | None] = {}
    target_parts: list[str] = []
    for part in parts:
        match = _SPEC_OPTION_RE.fullmatch(part)
        if match:
            opts[match.group(1)] = match.group(2) or match.group(3)
        else:
            target_parts.append(part)
    opts["target"] = "::".join(target_parts)
    return opts


def looks_like_windows_drive(spec: str) -> bool:
    return bool(_WINDOWS_DRIVE_RE.match(spec))


def _looks_like_bare_external_target(spec: str) -> bool:
    if looks_like_windows_drive(spec):
        return False
    match = _BARE_EXTERNAL_PREFIX_RE.match(spec)
    if match is None:
        return False
    suffix = spec[match.end() :]
    return any(marker in suffix for marker in ("/", "?", ":"))


def split_spec_symbols(spec: str) -> tuple[str, list[str]]:
    if ":" not in spec:
        return spec, []
    if spec.startswith("at://"):
        return spec, []
    if spec.startswith("whatsapp:"):
        return spec, []
    if _SOUNDCLOUD_URN_RE.match(spec.strip()):
        return spec, []
    if is_http_url(spec) or looks_like_windows_drive(spec):
        return spec, []
    if "://" in spec:
        return spec, []
    if _looks_like_bare_external_target(spec):
        return spec, []
    base, symbols = split_path_and_symbols(spec)
    if (
        symbols
        and os.path.isfile(base)
        and (os.sep in base or "/" in base or "." in base)
    ):
        return base, symbols
    try:
        from ..plugins.resolve import plugin_target_provider

        if plugin_target_provider(spec) is not None:
            return spec, []
    except Exception:
        pass
    from ..git.target import parse_git_target

    if parse_git_target(spec):
        return spec, []
    return base, symbols


def parse_git_url_target(url: str) -> GitTarget | None:
    from ..git.target import parse_git_target

    return parse_git_target(url)


def is_utf8_file(path: str, sample_size: int = 4096) -> bool:
    try:
        with open(path, "rb") as f:
            chunk = f.read(sample_size)
    except OSError:
        return False

    if not chunk:
        return True

    decoder = codecs.getincrementaldecoder("utf-8")()
    try:
        decoder.decode(chunk, final=False)
    except UnicodeDecodeError:
        return False

    return True


def _find_symbol_ranges(
    file_path: str, symbols: list[str], *, text: str | None = None
) -> dict[str, tuple[int, int]]:
    try:
        from ..render.map import find_symbol_ranges
    except Exception:
        return {}
    return find_symbol_ranges(file_path, symbols, text=text)


def warn_missing_symbols(path_label: str, symbols: list[str]) -> None:
    import sys

    print(
        f"Warning: symbol(s) not found in {path_label}: {', '.join(symbols)}",
        file=sys.stderr,
    )


def resolve_symbol_ranges(
    file_path: str,
    symbols: list[str] | None,
    *,
    text: str | None = None,
    ranges: list[tuple[int, int]] | None = None,
    warn_label: str | None = None,
    append_to_ranges: bool = False,
    keep_missing: bool = True,
    skip_on_missing: bool = False,
    warn_on_partial: bool = True,
) -> tuple[list[tuple[int, int]] | None, list[str] | None, bool]:
    if not symbols:
        return ranges, symbols, False

    match_map = _find_symbol_ranges(file_path, symbols, text=text)
    matched = [s for s in symbols if s in match_map]
    missing = [s for s in symbols if s not in match_map]

    if missing and (warn_on_partial or not matched):
        if warn_label:
            warn_missing_symbols(warn_label, missing)

    if not matched:
        if skip_on_missing and ranges is None:
            return ranges, symbols, True
        if keep_missing:
            return ranges, symbols, False
        return ranges, None, False

    sym_ranges = [match_map[s] for s in matched]
    if append_to_ranges and ranges:
        ranges = ranges + sym_ranges
    else:
        ranges = sym_ranges
    return ranges, matched, False


MARKITDOWN_PREFERRED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pdf",
        ".docx",
        ".pptx",
        ".xls",
        ".xlsx",
        ".csv",
        ".epub",
        ".msg",
        ".jpg",
        ".jpeg",
        ".png",
        ".gif",
        ".webp",
        ".heic",
        ".heif",
        ".avif",
        ".tif",
        ".tiff",
        ".wav",
        ".mp3",
        ".m4a",
        ".mp4",
    }
)

DISALLOWED_EXTENSIONS: frozenset[str] = frozenset({".zip"})

TEXTUAL_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "application/javascript",
        "application/xml",
        "application/x-yaml",
        "application/yaml",
    }
)

DISALLOWED_CONTENT_TYPES: frozenset[str] = frozenset(
    {"application/zip", "application/x-zip-compressed"}
)


_FTYP_BRANDS: dict[bytes, str] = {
    b"heic": ".heic",
    b"heix": ".heic",
    b"mif1": ".heic",
    b"avif": ".avif",
    b"avis": ".avif",
    b"M4A ": ".m4a",
    b"M4V ": ".mp4",
    b"qt  ": ".mov",
}


def detect_media_suffix(header: bytes) -> str | None:
    if len(header) < 3:
        return None

    if header[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if header[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if header[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if header[:4] in (b"II*\x00", b"MM\x00*"):
        return ".tiff"
    if header[:4] == b"%PDF":
        return ".pdf"
    if header[:4] == b"fLaC":
        return ".flac"
    if header[:4] == b"OggS":
        return ".ogg"
    if header[:3] == b"ID3" or header[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return ".mp3"

    if len(header) >= 12 and header[:4] == b"RIFF":
        riff_type = header[8:12]
        if riff_type == b"WEBP":
            return ".webp"
        if riff_type == b"WAVE":
            return ".wav"
        if riff_type == b"AVI ":
            return ".avi"

    if len(header) >= 12 and header[4:8] == b"ftyp":
        brand = header[8:12]
        return _FTYP_BRANDS.get(brand, ".mp4")

    return None


_CD_FILENAME_RE = re.compile(
    r"filename\*?=(?:UTF-8''|\"|')?(?P<name>[^\"';]+)", flags=re.IGNORECASE
)


def strip_content_type(value: str) -> str:
    return value.split(";", 1)[0].strip().lower()


def content_disposition_filename(value: str) -> str | None:
    if not value:
        return None
    match = _CD_FILENAME_RE.search(value)
    if not match:
        return None
    name = unquote(match.group("name").strip())
    return os.path.basename(name) if name else None


def infer_url_suffix(url: str, headers: dict[str, str]) -> str | None:
    path = unquote(urlparse(url).path or "")
    suffix = Path(path).suffix.lower()
    if suffix:
        return suffix
    filename = content_disposition_filename(headers.get("Content-Disposition", ""))
    if filename:
        cd_suffix = Path(filename).suffix.lower()
        if cd_suffix:
            return cd_suffix
    return None


def looks_like_text_content_type(content_type: str) -> bool:
    if not content_type:
        return False
    if content_type.startswith("text/"):
        return True
    if content_type in TEXTUAL_CONTENT_TYPES:
        return True
    if "json" in content_type:
        return True
    if content_type.endswith("+json"):
        return True
    if content_type.endswith("+xml"):
        return True
    return False


def remove_ansi(text: str) -> str:
    ansi_escape = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
    return ansi_escape.sub("", text)


_GIST_URL_RE = re.compile(
    r"^https?://gist\.github\.com/[^/]+/(?P<gist_id>[a-f0-9]+)(?:/|$)"
)


def parse_gist_url(url: str) -> str | None:
    match = _GIST_URL_RE.match(url)
    return match.group("gist_id") if match else None


def fetch_gist_files(gist_id: str) -> list[tuple[str, str]] | None:
    import requests

    api_url = f"https://api.github.com/gists/{gist_id}"
    headers = {"Accept": "application/vnd.github.v3+json"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"token {token}"
    try:
        r = requests.get(api_url, headers=headers, timeout=10)
        if r.status_code != 200:
            return None
        data = r.json()
        files = data.get("files", {})
        if not files:
            return None
        return [(f["filename"], f["raw_url"]) for f in files.values()]
    except Exception:
        return None
