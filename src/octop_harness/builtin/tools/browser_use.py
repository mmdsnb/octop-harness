"""Built-in tool: ``browser_use`` (backed by ``agent-browser`` CLI).

Exposes a single unified browser automation tool to the agent. Chrome process
lifecycle, per-user profile isolation, idle reaping, and Remote Browser panel
coexistence continue to be managed by ``octop-browser``; all page inspection
and interaction commands are executed via the ``agent-browser`` native CLI
attached over CDP (``--cdp <port>``).

Two ergonomic features are preserved on top of the raw CLI output:

1. **Per-profile action history.** Each call appends ``{action, success}`` to
   an in-process ring buffer keyed by ``profile`` (size 50, last 20 surfaced).
2. **Multimodal screenshot result.** Successful ``screenshot`` calls whose
   image lands on disk return LangChain content blocks
   ``[image_block, text_block]`` so dashboard previews and ``analyze_image``
   consume the saved file directly.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shlex
import shutil
import time
from pathlib import Path
from typing import Annotated, Any

from langchain_core.tools import tool
from pydantic import Field

from octop_harness.backends.utils import DEFENSIVE_OP_ERRORS
from octop_harness.security.ssrf import UnsafeAgentFetchUrlError, validate_agent_fetch_url

logger = logging.getLogger(__name__)

# ---- per-profile action history (ring buffer) ------------------------------

_HISTORY_MAX = 50
_HISTORY_WINDOW = 20
_history: dict[str, list[dict[str, Any]]] = {}

_PROFILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_IMAGE_PATH_RE = re.compile(r"""([^\s"'()]+\.(?:png|jpe?g|webp))""", re.IGNORECASE)
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

_DEFAULT_TIMEOUT_SECONDS = 120.0
_MAX_OUTPUT_CHARS = 64_000

# Flags managed automatically by browser_use to guarantee per-user isolation.
_DISALLOWED_FLAGS = frozenset(
    {
        "--cdp",
        "--session",
        "--session-name",
        "--profile",
        "--user-data-dir",
        "--executable-path",
        "--auto-connect",
        "--provider",
    }
)

_URL_SUBCOMMANDS = frozenset({"open", "goto", "navigate"})

_STALE_CDP_MARKERS = (
    "connection refused",
    "econnrefused",
    "target closed",
    "browser has been closed",
    "failed to connect",
    "websocket",
    "broken pipe",
    "session closed",
    "not connected",
    "cdp",
)


def _record_history(profile: str, action: str, success: bool) -> int:
    """Append an entry to the profile's history; return the post-append size."""
    bucket = _history.setdefault(profile, [])
    bucket.append({"action": action, "success": success})
    if len(bucket) > _HISTORY_MAX:
        del bucket[: len(bucket) - _HISTORY_MAX]
    return len(bucket)


def _history_payload(profile: str) -> dict[str, Any]:
    bucket = _history.get(profile, [])
    return {
        "action_history": bucket[-_HISTORY_WINDOW:],
        "total_actions_in_session": len(bucket),
    }


def _reset_history_for_tests() -> None:
    """Clear the in-process history. Test-only helper."""
    _history.clear()


# ---- binary & runtime helpers ----------------------------------------------


def _find_agent_browser() -> str | None:
    """Locate the ``agent-browser`` executable."""
    override = os.environ.get("OCTOP_AGENT_BROWSER_BIN", "").strip()
    if override:
        return override if os.path.isfile(override) else shutil.which(override)
    return shutil.which("agent-browser")


def _command_timeout() -> float:
    raw = os.environ.get("OCTOP_AGENT_BROWSER_TIMEOUT", "").strip()
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return _DEFAULT_TIMEOUT_SECONDS


def _screenshots_dir() -> Path:
    """Resolve the allowlisted screenshots directory shared with Octop preview."""
    try:
        from octop_browser.settings import settings as hb_settings

        shots = Path(hb_settings.screenshots_dir)
    except Exception:
        shots = Path.home() / ".octop-browser" / "screenshots"
    shots.mkdir(parents=True, exist_ok=True)
    return shots


def _strip_ansi(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text)


def _truncate_output(text: str) -> str:
    if len(text) <= _MAX_OUTPUT_CHARS:
        return text
    return text[:_MAX_OUTPUT_CHARS] + f"\n...[truncated {len(text) - _MAX_OUTPUT_CHARS} chars]"


# ---- parsing & safety guards -----------------------------------------------


def _parse_command(command: str) -> tuple[list[str], str | None]:
    """Split a CLI command string into args, stripping a leading ``agent-browser``."""
    raw = (command or "").strip()
    if not raw:
        return [], "command must not be empty (e.g. 'open https://example.com' or 'snapshot -i')."
    try:
        args = shlex.split(raw, posix=True)
    except ValueError as exc:
        return [], f"invalid command quoting: {exc}"
    if args and args[0] == "agent-browser":
        args = args[1:]
    if not args:
        return [], "command must include an agent-browser subcommand (e.g. 'snapshot -i')."
    return args, None


def _extract_positional_args(args: list[str]) -> list[str]:
    """Return non-flag positional tokens after the subcommand."""
    positionals: list[str] = []
    after_sep = False
    i = 1
    while i < len(args):
        tok = args[i]
        if after_sep:
            positionals.append(tok)
            i += 1
            continue
        if tok == "--":
            after_sep = True
            i += 1
            continue
        if tok.startswith("-"):
            # Flags taking a value in common commands; if written with '=' it's single-token.
            if "=" not in tok and tok in {
                "--screenshot-dir",
                "--screenshot-format",
                "--screenshot-quality",
                "--threshold",
                "--timeout",
                "--headers",
                "--by",
                "--ref",
                "-o",
                "--output",
                "-d",
                "--depth",
                "-s",
                "--selector",
            }:
                i += 2
                continue
            i += 1
            continue
        positionals.append(tok)
        i += 1
    return positionals


def _guard_navigation_url(subcmd: str, positionals: list[str]) -> str | None:
    """Validate target URLs for navigation commands against SSRF rules."""
    url: str | None = None
    if subcmd in _URL_SUBCOMMANDS and positionals:
        url = positionals[0]
    elif subcmd == "read" and positionals:
        target = positionals[0]
        if "://" in target or target.lower().startswith(("http:", "https:", "file:", "ftp:")):
            url = target
    elif subcmd == "tab" and len(positionals) >= 2 and positionals[0].lower() == "new":
        url = positionals[1]
    if not url:
        return None
    try:
        validate_agent_fetch_url(url)
    except UnsafeAgentFetchUrlError as exc:
        return str(exc)
    return None


def _guard_screenshot_paths(args: list[str], positionals: list[str]) -> str | None:
    """Reject parent-directory segments in screenshot output paths."""
    candidates = list(positionals)
    for i, tok in enumerate(args[1:], start=1):
        if tok == "--screenshot-dir" and i + 1 < len(args):
            candidates.append(args[i + 1])
        elif tok.startswith("--screenshot-dir="):
            candidates.append(tok.split("=", 1)[1])
    for candidate in candidates:
        if ".." in Path(candidate).parts:
            return "screenshot path must not contain '..'"
    return None


def _guard_request(profile: str, args: list[str]) -> str | None:
    """Enforce profile isolation, SSRF protection, and screenshot path safety."""
    if not _PROFILE_RE.fullmatch(profile):
        return "profile must be 1-64 characters of letters, digits, '_' or '-'"

    for tok in args:
        if tok == "--":
            break
        flag_name = tok.split("=", 1)[0]
        if flag_name in _DISALLOWED_FLAGS:
            return f"flag '{flag_name}' is managed automatically by browser_use; omit it."

    subcmd = args[0].lower()
    if subcmd == "connect":
        return "'connect' is managed automatically by browser_use; run browser commands directly."

    positionals = _extract_positional_args(args)
    url_err = _guard_navigation_url(subcmd, positionals)
    if url_err:
        return url_err
    if subcmd == "screenshot":
        return _guard_screenshot_paths(args, positionals)
    return None


def _is_stale_cdp_error(output: str) -> bool:
    low = output.lower()
    return any(marker in low for marker in _STALE_CDP_MARKERS)


# ---- Chrome lifecycle bridge (via octop-browser) ---------------------------


async def _ensure_cdp_port(profile: str) -> tuple[int, Any]:
    """Ensure the user's isolated Chrome profile is running and return ``(port, idle_controller)``."""
    from octop_browser.cdp.launcher import launch_or_attach
    from octop_browser.idle import idle_controller_for
    from octop_browser.mode import normalize_mode, resolve_headless
    from octop_browser.profile import ProfileManager
    from octop_browser.settings import settings as hb_settings

    pm = ProfileManager()
    prof = pm.get_or_create(profile)
    mode = normalize_mode(getattr(hb_settings, "mode", None))
    headless = resolve_headless(mode)
    await launch_or_attach(prof, headless=headless)

    idle = idle_controller_for(prof, hb_settings)
    if idle is not None:
        idle.start()
    return prof.cdp_port, idle


async def _close_profile_browser(profile: str, *, kill: bool, binary: str | None) -> str:
    """Close the agent-browser session daemon and optionally terminate Chrome."""
    session_name = f"octop-{profile}"
    if binary:
        try:
            proc = await asyncio.create_subprocess_exec(
                binary,
                "--session",
                session_name,
                "close",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await asyncio.wait_for(proc.communicate(), timeout=10.0)
        except Exception:
            logger.debug("agent-browser session close skipped for %s", session_name, exc_info=True)

    try:
        from octop_browser.cdp.launcher import terminate_browser
        from octop_browser.profile import ProfileManager
        from octop_browser.settings import settings as hb_settings
        from octop_browser.tool_interface import _drop_session

        await _drop_session(profile)
        if kill:
            prof = ProfileManager().get_or_create(profile)
            await terminate_browser(prof, cdp_host=hb_settings.cdp_host)
    except Exception:
        logger.debug("octop-browser close cleanup skipped for %s", profile, exc_info=True)

    return f"Closed browser session for profile '{profile}'" + (" (Chrome terminated)." if kill else ".")


async def _exec_agent_browser(
    binary: str,
    *,
    session_name: str,
    cdp_port: int,
    cli_args: list[str],
    env: dict[str, str],
    timeout: float,
) -> tuple[int, str, str]:
    """Run ``agent-browser`` once and return ``(returncode, stdout, stderr)``."""
    cmd = [binary, "--session", session_name, "--cdp", str(cdp_port), *cli_args]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        proc.kill()
        await proc.communicate()
        return 124, "", f"agent-browser timed out after {timeout:.0f}s"

    stdout = _strip_ansi(stdout_b.decode("utf-8", errors="replace"))
    stderr = _strip_ansi(stderr_b.decode("utf-8", errors="replace"))
    return proc.returncode or 0, stdout, stderr


# ---- result formatting -----------------------------------------------------


def _envelope(
    *,
    action: str,
    profile: str,
    success: bool,
    content: Any,
    error: str | None,
    metrics: dict[str, Any] | None,
    metadata: dict[str, Any] | None,
) -> str:
    """Build the standard JSON envelope returned for non-screenshot actions."""
    payload: dict[str, Any] = {
        "tool": "browser_use",
        "action": action,
        "profile": profile,
        "success": success,
        "content": content,
        "error": error,
        "metrics": metrics or {},
        "metadata": metadata,
        **_history_payload(profile),
    }
    return json.dumps(payload, ensure_ascii=False)


def _find_saved_screenshot(cli_args: list[str], output: str) -> Path | None:
    """Locate the PNG/JPEG path written by ``agent-browser screenshot``."""
    for match in reversed(list(_IMAGE_PATH_RE.finditer(output))):
        candidate = Path(match.group(1)).expanduser()
        if candidate.is_file():
            return candidate
    for pos in reversed(_extract_positional_args(cli_args)):
        candidate = Path(pos).expanduser()
        if candidate.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"} and candidate.is_file():
            return candidate
    return None


def _screenshot_blocks(
    *,
    profile: str,
    saved_path: Path,
    metrics: dict[str, Any],
    caption_output: str,
) -> list[dict[str, Any]]:
    """Build ``[image_block, text_block]`` for a successful screenshot."""
    abs_path = saved_path.expanduser().absolute()
    suffix = abs_path.suffix.lower()
    media_type = "image/jpeg" if suffix in {".jpg", ".jpeg"} else "image/webp" if suffix == ".webp" else "image/png"
    image_block: dict[str, Any] = {
        "type": "image",
        "source": {
            "type": "url",
            "url": abs_path.as_uri(),
            "media_type": media_type,
        },
        "filename": abs_path.name,
        "path": str(abs_path),
    }

    size_kb = round(abs_path.stat().st_size / 1024, 1)
    summary_lines = [f"Browser screenshot saved to {abs_path} ({size_kb} KB, profile={profile})."]
    cleaned = caption_output.strip()
    if cleaned:
        summary_lines.append(cleaned)
    summary_lines.append("Use analyze_image on this path whenever you need to inspect visual details.")
    text_block: dict[str, Any] = {
        "type": "text",
        "text": "\n".join(summary_lines),
        "metrics": metrics,
        **_history_payload(profile),
    }
    return [image_block, text_block]


# ---- tool entry point ------------------------------------------------------


async def _run_with_recovery(
    binary: str,
    *,
    profile: str,
    cli_args: list[str],
    cdp_port: int,
    idle_ctrl: Any,
) -> tuple[int, str, str, int]:
    """Execute ``agent-browser`` with idle-controller tracking and one stale-CDP retry."""
    session_name = f"octop-{profile}"
    env = dict(os.environ)
    env["AGENT_BROWSER_SCREENSHOT_DIR"] = str(_screenshots_dir())
    timeout = _command_timeout()

    if idle_ctrl is not None:
        idle_ctrl.activity_started()
    try:
        rc, stdout, stderr = await _exec_agent_browser(
            binary,
            session_name=session_name,
            cdp_port=cdp_port,
            cli_args=cli_args,
            env=env,
            timeout=timeout,
        )
        if rc != 0 and _is_stale_cdp_error(f"{stderr}\n{stdout}"):
            logger.info("browser_use detected stale CDP connection for %s; resetting daemon and retrying", profile)
            await _close_profile_browser(profile, kill=False, binary=binary)
            cdp_port, _ = await _ensure_cdp_port(profile)
            rc, stdout, stderr = await _exec_agent_browser(
                binary,
                session_name=session_name,
                cdp_port=cdp_port,
                cli_args=cli_args,
                env=env,
                timeout=timeout,
            )
    finally:
        if idle_ctrl is not None:
            idle_ctrl.activity_finished()
    return rc, stdout, stderr, cdp_port


def _format_exec_result(
    *,
    subcmd: str,
    profile: str,
    cli_args: list[str],
    rc: int,
    stdout: str,
    stderr: str,
    cdp_port: int,
    duration_ms: int,
) -> Any:
    metrics = {"duration_ms": duration_ms}
    success = rc == 0
    _record_history(profile, subcmd, success=success)

    if not success:
        err_text = _truncate_output(stderr.strip() or stdout.strip() or f"agent-browser exited with code {rc}")
        return _envelope(
            action=subcmd,
            profile=profile,
            success=False,
            content="",
            error=err_text,
            metrics=metrics,
            metadata={"returncode": rc, "cdp_port": cdp_port},
        )

    out_text = _truncate_output(stdout.strip() or stderr.strip())
    if subcmd == "screenshot":
        saved = _find_saved_screenshot(cli_args, out_text)
        if saved is not None:
            return _screenshot_blocks(
                profile=profile,
                saved_path=saved,
                metrics=metrics,
                caption_output=out_text,
            )

    return _envelope(
        action=subcmd,
        profile=profile,
        success=True,
        content=out_text,
        error=None,
        metrics=metrics,
        metadata={"cdp_port": cdp_port},
    )


@tool
async def browser_use(
    command: Annotated[
        str,
        Field(
            description=(
                "agent-browser command (without leading 'agent-browser'), e.g. "
                "'open https://example.com', 'snapshot -i', 'click @e3', "
                "'fill @e5 \"hello\"', 'press Enter', 'keyboard type \"#topic\"', "
                "'mouse move 100 200', 'wait --text Done', "
                "'upload @e4 /path/to/file.png', 'screenshot', 'get url', "
                "'tab list', 'eval \"document.title\"', 'close'."
            )
        ),
    ],
    *,
    profile: Annotated[
        str,
        Field(default="default", description="Browser profile for cookie persistence."),
    ] = "default",
) -> Any:
    """Control a real Chromium browser via ``agent-browser`` over CDP.

    Profile isolation, login cookies, and Chrome startup are handled
    automatically — do NOT pass ``--cdp``, ``--session``, or ``--profile``.

    Recommended workflow (prefer native actions over ``eval``):
    1. Navigate: ``open https://example.com`` (or ``tab list`` / ``tab new <url>`` / ``tab <index>``).
    2. Inspect interactive elements: ``snapshot -i`` (returns compact tree with ``@e1``, ``@e2`` refs).
       Use ``snapshot`` (without ``-i``) or ``get text <sel>`` / ``get url`` / ``get title`` to read state.
    3. Interact natively:
       - ``click @e3`` / ``dblclick @e3`` / ``hover @e3`` / ``focus @e3``
       - ``fill @e5 "value"`` / ``type @e5 "text"`` / ``keyboard type "text"`` (types at focus without blur)
       - ``press Enter`` / ``press ArrowDown`` / ``press Control+a``
       - ``mouse move <x> <y>`` / ``mouse down`` / ``mouse up`` / ``mouse wheel <dy>`` (coordinate clicks)
       - ``select @e6 "Option"`` / ``check @e7`` / ``upload @e8 /abs/path.png``
       - ``scroll down 600`` / ``scrollintoview @e9``
       - ``wait --text "Saved"`` / ``wait --load networkidle`` / ``wait 1500``
       - ``find text "Submit" click`` / ``find role button --name "Save" click``
    4. Visual check: ``screenshot`` (or ``--full`` / ``--annotate``), then call ``analyze_image`` on the path.
    5. JavaScript fallback: ``eval "<js>"`` only when native inspection/actions cannot do the job.
    6. Session cleanup: ``close`` (or ``close --kill`` to terminate Chrome while keeping cookies).
    """
    cli_args, err = _parse_command(command)
    subcmd = cli_args[0].lower() if cli_args else "invalid"
    if not err:
        err = _guard_request(profile, cli_args)
    if err:
        _record_history(profile, subcmd, success=False)
        return _envelope(
            action=subcmd, profile=profile, success=False, content="", error=err, metrics=None, metadata=None
        )

    binary = _find_agent_browser()
    if subcmd in {"close", "close_session"}:
        kill = subcmd == "close_session" or "--kill" in cli_args[1:]
        msg = await _close_profile_browser(profile, kill=kill, binary=binary)
        _record_history(profile, subcmd, success=True)
        return _envelope(
            action=subcmd,
            profile=profile,
            success=True,
            content=msg,
            error=None,
            metrics=None,
            metadata={"kill": kill},
        )

    if not binary:
        _record_history(profile, subcmd, success=False)
        return _envelope(
            action=subcmd,
            profile=profile,
            success=False,
            content="",
            error="agent-browser binary not found in PATH. Install agent-browser or set OCTOP_AGENT_BROWSER_BIN.",
            metrics=None,
            metadata=None,
        )

    t0 = time.monotonic()
    try:
        cdp_port, idle_ctrl = await _ensure_cdp_port(profile)
        rc, stdout, stderr, cdp_port = await _run_with_recovery(
            binary,
            profile=profile,
            cli_args=cli_args,
            cdp_port=cdp_port,
            idle_ctrl=idle_ctrl,
        )
    except DEFENSIVE_OP_ERRORS as exc:
        _record_history(profile, subcmd, success=False)
        return _envelope(
            action=subcmd,
            profile=profile,
            success=False,
            content="",
            error=f"{type(exc).__name__}: {exc}",
            metrics={"duration_ms": int((time.monotonic() - t0) * 1000)},
            metadata=None,
        )

    return _format_exec_result(
        subcmd=subcmd,
        profile=profile,
        cli_args=cli_args,
        rc=rc,
        stdout=stdout,
        stderr=stderr,
        cdp_port=cdp_port,
        duration_ms=int((time.monotonic() - t0) * 1000),
    )
