#!/usr/bin/env python3
"""Simple Ollama-like CLI for the local llama-server router."""

import argparse
import json
import os
from pathlib import Path
import readline
import select
import shutil
import subprocess
import sys
import termios
import threading
import time
import tty

import httpx

__version__ = "0.2.0"

BASE_URL = os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:8080").rstrip("/")


def _default_hf_hub_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


HF_HUB_DIR = _default_hf_hub_dir()
HISTORY_FILE = (
    Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    / "llama_cli_history"
)


def _use_color(stream=None) -> bool:
    target = stream or sys.stdout
    return not os.environ.get("NO_COLOR") and hasattr(target, "isatty") and target.isatty()


def _c(code: str, text: str, stream=None) -> str:
    if not _use_color(stream):
        return text
    return f"\033[{code}m{text}\033[0m"


def _rl_c(code: str, text: str) -> str:
    if not _use_color(sys.stdout):
        return text
    return f"\x01\033[{code}m\x02{text}\x01\033[0m\x02"


def _conn_error(exc: Exception) -> str:
    return (
        f"Could not connect to llama-server at {BASE_URL}: {exc}\n"
        "Make sure llama-server is running (or set LLAMA_SERVER_URL / --url)."
    )


def _extract_hf_repo(args_list: list[str]) -> str | None:
    for i, arg in enumerate(args_list):
        if arg == "--hf-repo" and i + 1 < len(args_list):
            return args_list[i + 1]
    return None


def _hf_repo_dir(hf_repo: str | None) -> Path | None:
    if not hf_repo:
        return None
    repo_id = hf_repo.split(":", 1)[0].strip()
    if "/" not in repo_id:
        return None
    slug = repo_id.replace("/", "--")
    return HF_HUB_DIR / f"models--{slug}"


def _hf_blobs_dir(hf_repo: str | None) -> Path | None:
    repo_dir = _hf_repo_dir(hf_repo)
    return (repo_dir / "blobs") if repo_dir is not None else None


def _hf_is_cached(hf_repo: str | None) -> bool:
    repo_dir = _hf_repo_dir(hf_repo)
    if repo_dir is None or not repo_dir.exists():
        return False
    blobs_dir = repo_dir / "blobs"
    if not blobs_dir.exists() or any(blobs_dir.glob("*.downloadInProgress")):
        return False
    snapshots_dir = repo_dir / "snapshots"
    return snapshots_dir.exists() and any(snapshots_dir.glob("*/*.gguf"))


def _dir_bytes(path: Path | None) -> int:
    if path is None or not path.exists():
        return 0
    total = 0
    try:
        for entry in path.iterdir():
            if entry.is_file():
                try:
                    total += entry.stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


def _fmt_bytes(num_bytes: int, empty: str = "-") -> str:
    if num_bytes <= 0:
        return empty
    gb = num_bytes / (1024**3)
    if gb >= 1.0:
        return f"{gb:.2f} GB"
    mb = num_bytes / (1024**2)
    return f"{mb:.1f} MB"


def fetch_models() -> list[dict[str, object]]:
    resp = httpx.get(f"{BASE_URL}/v1/models", timeout=10.0)
    resp.raise_for_status()
    raw = resp.json().get("data") or []

    cache_ids = {
        m.get("id") for m in raw if m.get("source") == "cache" and m.get("id")
    }
    models: list[dict[str, object]] = []
    for m in raw:
        st = m.get("status")
        if isinstance(st, dict):
            status_val = st.get("value") or "unknown"
            args_list = st.get("args") or []
        else:
            status_val = st or "unknown"
            args_list = []
        source = m.get("source") or "unknown"
        hf_repo = _extract_hf_repo(args_list)
        cached = (
            source == "cache"
            or (hf_repo in cache_ids)
            or _hf_is_cached(hf_repo if isinstance(hf_repo, str) else None)
        )
        blobs_dir = _hf_blobs_dir(hf_repo if isinstance(hf_repo, str) else None)
        models.append(
            {
                "id": m.get("id") or "",
                "status": status_val,
                "source": source,
                "hf_repo": hf_repo,
                "cached": cached,
                "size_bytes": _dir_bytes(blobs_dir),
            }
        )
    return models


def _display_models(models: list[dict[str, object]]) -> list[dict[str, object]]:
    preset_hf_repos = {
        m["hf_repo"] for m in models if m["source"] == "preset" and m["hf_repo"]
    }
    return [
        m
        for m in models
        if m["source"] == "preset"
        or (m["source"] == "cache" and m["id"] not in preset_hf_repos)
    ]


def _resolve_model(query: str, models: list[dict[str, object]]) -> str | None:
    display = _display_models(models)
    exact = next((m for m in display if m["id"] == query), None)
    if exact:
        return str(exact["id"])

    q = query.lower()
    matches = [m for m in display if q in str(m["id"]).lower()]
    if not matches:
        raise RuntimeError(f"Unknown model '{query}'. Run 'llama list' to see presets.")
    if len(matches) == 1:
        return str(matches[0]["id"])
    if sys.stdin.isatty() and sys.stdout.isatty():
        return _select_model(matches, filter_display=False)
    names = ", ".join(str(m["id"]) for m in matches)
    raise RuntimeError(f"Ambiguous model '{query}'; matches: {names}")


def _style_status(status: str) -> str:
    if status == "loaded":
        return _c("32", status)
    if status == "loading":
        return _c("33", status)
    return _c("2", status)


def _print_table(rows: list[dict[str, object]]) -> None:
    headers = ("MODEL", "STATUS", "CACHE", "SIZE")
    raw_rows = [
        (
            str(m["id"]),
            str(m["status"]),
            "cached" if m["cached"] else "not downloaded",
            _fmt_bytes(int(m["size_bytes"])),
        )
        for m in rows
    ]
    widths = [
        max([len(headers[i])] + [len(r[i]) for r in raw_rows]) for i in range(4)
    ]
    print(
        f"  {headers[0]:<{widths[0]}}  {headers[1]:<{widths[1]}}  "
        f"{headers[2]:<{widths[2]}}  {headers[3]}"
    )
    for m_id, status, cache_label, size_str in raw_rows:
        status_pad = " " * (widths[1] - len(status))
        cache_styled = (
            _c("36", cache_label) if cache_label == "cached" else _c("2", cache_label)
        )
        cache_pad = " " * (widths[2] - len(cache_label))
        print(
            f"  {m_id:<{widths[0]}}  {_style_status(status)}{status_pad}  "
            f"{cache_styled}{cache_pad}  {size_str}"
        )


def list_models() -> int:
    try:
        models = fetch_models()
    except httpx.HTTPError as exc:
        print(_conn_error(exc), file=sys.stderr)
        return 1

    print(f"Models on {BASE_URL}:")
    _print_table(_display_models(models))
    print("\nUsage:")
    print("  llama chat [-s SYSTEM] [--no-think]      Pick a model from a menu")
    print("  llama <model> [-s SYSTEM] [--no-think]   Interactive chat (supports substrings)")
    print("  llama <model> \"<prompt>\"                 One-shot prompt (or pipe stdin)")
    print("  llama ps                                 Show loaded/loading models")
    print("  llama pull [model|all]                   Pre-download model(s) into cache")
    print("  llama stop [model|all]                   Unload model(s) to free VRAM")
    print("  llama completion <bash|zsh|fish>         Print shell completion script")
    return 0


def ps_models() -> int:
    try:
        models = fetch_models()
    except httpx.HTTPError as exc:
        print(_conn_error(exc), file=sys.stderr)
        return 1

    active = [
        m for m in _display_models(models) if m["status"] in ("loaded", "loading")
    ]
    if not active:
        print("No models currently loaded.")
        return 0
    _print_table(active)
    return 0


def _unload_model(model: str) -> None:
    resp = httpx.post(f"{BASE_URL}/models/unload", json={"model": model}, timeout=15.0)
    if resp.status_code >= 400:
        raise RuntimeError(
            f"Failed to unload '{model}': HTTP {resp.status_code}: {resp.text}"
        )


def stop_models(target: str | None) -> int:
    try:
        models = fetch_models()
        active = [
            m for m in _display_models(models) if m["status"] in ("loaded", "loading")
        ]
        if target is None:
            if not active:
                print("No models currently loaded.")
                return 0
            if not (sys.stdin.isatty() and sys.stdout.isatty()):
                print("Usage: llama stop <model|all>", file=sys.stderr)
                return 1
            chosen = _select_model(active, filter_display=False)
            if not chosen:
                return 0
            _unload_model(chosen)
            print(f"Unloaded {chosen}.")
            return 0

        if target == "all":
            if not active:
                print("No models currently loaded.")
                return 0
            for m in active:
                model_id = str(m["id"])
                _unload_model(model_id)
                print(f"Unloaded {model_id}.")
            return 0

        resolved = _resolve_model(target, models)
        if not resolved:
            return 0
        _unload_model(resolved)
        print(f"Unloaded {resolved}.")
        return 0
    except httpx.HTTPError as exc:
        print(_conn_error(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def ensure_model_ready(model: str, unload_after: bool = False) -> None:
    models = fetch_models()
    info = next((m for m in models if m["id"] == model), None)
    if info is None:
        raise RuntimeError(f"Unknown model '{model}'. Run 'llama list' to see presets.")

    if info["status"] == "loaded":
        if unload_after:
            _unload_model(model)
        else:
            print(f"Model '{model}' is already loaded.", file=sys.stderr)
        return

    blobs_dir = _hf_blobs_dir(
        info["hf_repo"] if isinstance(info["hf_repo"], str) else None
    )
    load_error: list[str] = []

    def _trigger_load() -> None:
        try:
            with httpx.Client(timeout=None) as client:
                resp = client.post(f"{BASE_URL}/models/load", json={"model": model})
                if resp.status_code >= 400:
                    body = resp.text.strip()
                    if "already" not in body.lower():
                        load_error.append(f"HTTP {resp.status_code}: {body}")
        except httpx.HTTPError as exc:
            load_error.append(str(exc))

    if info["status"] != "loading":
        t = threading.Thread(target=_trigger_load, daemon=True)
        t.start()

    saw_loading = info["status"] == "loading"
    prev_bytes = _dir_bytes(blobs_dir)
    prev_time = time.monotonic()
    last_line_len = 0

    try:
        while True:
            time.sleep(2.0)
            if load_error:
                if last_line_len:
                    sys.stderr.write("\n")
                raise RuntimeError(f"Failed to load '{model}': {load_error[0]}")

            current = next((m for m in fetch_models() if m["id"] == model), None)
            status = str(current["status"]) if current else "unknown"

            now = time.monotonic()
            cur_bytes = _dir_bytes(blobs_dir)
            dt = max(now - prev_time, 0.001)
            rate_mb_s = max(cur_bytes - prev_bytes, 0) / dt / (1024**2)
            prev_bytes = cur_bytes
            prev_time = now

            if status == "loading":
                saw_loading = True

            msg = (
                f"\rDownloading/loading {model}... "
                f"{_fmt_bytes(cur_bytes, empty='0.0 MB')} ({rate_mb_s:.1f} MB/s) [{status}]"
            )
            pad = " " * max(last_line_len - len(msg), 0)
            sys.stderr.write(msg + pad)
            sys.stderr.flush()
            last_line_len = len(msg)

            if status == "loaded":
                sys.stderr.write("\n")
                sys.stderr.flush()
                print(f"Model '{model}' is ready.", file=sys.stderr)
                break

            if saw_loading and status == "unloaded":
                sys.stderr.write("\n")
                sys.stderr.flush()
                raise RuntimeError(
                    f"Model '{model}' failed to load (returned to unloaded). "
                    "Check 'journalctl --user -u llama-server.service'."
                )
    except KeyboardInterrupt:
        if last_line_len:
            sys.stderr.write("\n")
            sys.stderr.flush()
        raise RuntimeError(f"Interrupted while loading '{model}'.")

    if unload_after:
        _unload_model(model)


def _prepare_model_if_needed(model: str) -> None:
    try:
        models = fetch_models()
    except httpx.HTTPError as exc:
        raise RuntimeError(_conn_error(exc)) from exc
    info = next((m for m in models if m["id"] == model), None)
    if info is None:
        raise RuntimeError(f"Unknown model '{model}'. Run 'llama list' to see presets.")
    if not info["cached"] or info["status"] == "loading":
        if not info["cached"]:
            print(
                f"Model '{model}' is not cached locally; downloading from Hugging Face...",
                file=sys.stderr,
            )
        ensure_model_ready(model, unload_after=False)


def pull_models(target: str | None) -> int:
    try:
        models = fetch_models()
        uncached = [
            m
            for m in _display_models(models)
            if m["source"] == "preset" and not m["cached"]
        ]
        if target is None:
            if not uncached:
                print("All preset models are already cached.")
                return 0
            if not (sys.stdin.isatty() and sys.stdout.isatty()):
                print("Usage: llama pull <model|all>", file=sys.stderr)
                return 1
            chosen = _select_model(uncached, filter_display=False)
            if not chosen:
                return 0
            ensure_model_ready(chosen, unload_after=True)
            return 0

        if target == "all":
            if not uncached:
                print("All preset models are already cached.")
                return 0
            for m in uncached:
                model_id = str(m["id"])
                print(f"Pulling {model_id}...")
                ensure_model_ready(model_id, unload_after=True)
            return 0

        resolved = _resolve_model(target, models)
        if not resolved:
            return 0
        ensure_model_ready(resolved, unload_after=True)
        return 0
    except httpx.HTTPError as exc:
        print(_conn_error(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def stream_chat(
    model: str,
    messages: list[dict[str, str]],
    no_think: bool = False,
    temperature: float | None = None,
    show_stats: bool = False,
) -> str:
    payload: dict[str, object] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if no_think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if temperature is not None:
        payload["temperature"] = temperature

    content_parts: list[str] = []
    in_thinking = False
    think_at_line_start = True
    use_ansi = _use_color(sys.stdout)
    use_spinner = hasattr(sys.stderr, "isatty") and sys.stderr.isatty()
    spinner_stop = threading.Event()
    spinner_cleared = threading.Event()
    first_token = False
    start_time = time.monotonic()
    completion_tokens = 0
    tok_per_sec: float | None = None

    def _spin() -> None:
        frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
        i = 0
        while not spinner_stop.is_set():
            sys.stderr.write(f"\r{_c('2', f'{frames[i % len(frames)]} Waiting for {model}...', sys.stderr)}")
            sys.stderr.flush()
            i += 1
            spinner_stop.wait(0.08)
        sys.stderr.write("\r\x1b[K")
        sys.stderr.flush()
        spinner_cleared.set()

    def _clear_spinner() -> None:
        if use_spinner and not spinner_stop.is_set():
            spinner_stop.set()
            spinner_cleared.wait(timeout=0.5)

    if use_spinner:
        threading.Thread(target=_spin, daemon=True).start()

    try:
        with httpx.Client(timeout=None) as client:
            with client.stream(
                "POST", f"{BASE_URL}/v1/chat/completions", json=payload
            ) as resp:
                if resp.status_code >= 400:
                    _clear_spinner()
                    body = resp.read().decode("utf-8", errors="ignore")
                    raise RuntimeError(f"HTTP {resp.status_code}: {body}")

                for line in resp.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    raw = line[6:]
                    if raw == "[DONE]":
                        break
                    chunk = json.loads(raw)
                    usage = chunk.get("usage")
                    if isinstance(usage, dict) and usage.get("completion_tokens"):
                        completion_tokens = int(usage["completion_tokens"])
                    timings = chunk.get("timings")
                    if isinstance(timings, dict):
                        if timings.get("predicted_n"):
                            completion_tokens = int(timings["predicted_n"])
                        if timings.get("predicted_per_second"):
                            tok_per_sec = float(timings["predicted_per_second"])

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}

                    think = delta.get("reasoning_content")
                    if think:
                        if not first_token:
                            _clear_spinner()
                            first_token = True
                        if not in_thinking:
                            if use_ansi:
                                sys.stdout.write("\033[2m┌─ thinking\033[0m\n\033[2m│ \033[3m")
                            in_thinking = True
                        if use_ansi:
                            sys.stdout.write(think.replace("\n", "\033[0m\n\033[2m│ \033[3m"))
                            think_at_line_start = think.endswith("\n")
                        else:
                            sys.stdout.write(think)
                        sys.stdout.flush()

                    text = delta.get("content")
                    if text:
                        if not first_token:
                            _clear_spinner()
                            first_token = True
                        if in_thinking:
                            if use_ansi:
                                prefix = "" if think_at_line_start else "\n"
                                sys.stdout.write(f"\033[0m{prefix}\033[2m└─ response\033[0m\n")
                            else:
                                sys.stdout.write("\n\n")
                            in_thinking = False
                        sys.stdout.write(text)
                        sys.stdout.flush()
                        content_parts.append(text)
    finally:
        _clear_spinner()
        if in_thinking and use_ansi:
            sys.stdout.write("\033[0m")

    sys.stdout.write("\n")
    sys.stdout.flush()

    if show_stats:
        elapsed = max(time.monotonic() - start_time, 0.001)
        if completion_tokens:
            tps = tok_per_sec if tok_per_sec is not None else (completion_tokens / elapsed)
            summary = f"[{completion_tokens} tokens · {tps:.1f} tok/s · {elapsed:.1f}s]"
        else:
            summary = f"[{elapsed:.1f}s]"
        print(_c("2", summary, sys.stderr), file=sys.stderr)

    return "".join(content_parts)


def _setup_readline() -> None:
    try:
        if HISTORY_FILE.exists():
            readline.read_history_file(HISTORY_FILE)
        readline.set_history_length(500)
    except OSError:
        pass


def _save_readline() -> None:
    try:
        HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        readline.write_history_file(HISTORY_FILE)
    except OSError:
        pass


def _read_key(fd: int) -> str:
    ch = os.read(fd, 1)
    if ch == b"\x1b":
        if select.select([fd], [], [], 0.05)[0]:
            ch2 = os.read(fd, 1)
            if ch2 == b"[" and select.select([fd], [], [], 0.05)[0]:
                ch3 = os.read(fd, 1)
                if ch3 == b"A":
                    return "UP"
                if ch3 == b"B":
                    return "DOWN"
        return "ESC"
    if ch in (b"\r", b"\n"):
        return "ENTER"
    if ch in (b"\x03", b"\x04"):
        return "CANCEL"
    return ch.decode("utf-8", errors="ignore")


def _select_model(
    models: list[dict[str, object]],
    current: str | None = None,
    filter_display: bool = True,
) -> str | None:
    display = _display_models(models) if filter_display else models
    if not display:
        print("No models available.")
        return None
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print(
            "Interactive model selector requires a TTY. Pass a model name directly.",
            file=sys.stderr,
        )
        return None

    idx = 0
    if current:
        for i, m in enumerate(display):
            if m["id"] == current:
                idx = i
                break

    name_width = max(len(str(m["id"])) for m in display)
    total_lines = len(display) + 1
    fd = sys.stdin.fileno()
    old_attrs = termios.tcgetattr(fd)
    drawn = False

    def _render(move_up: bool) -> None:
        nonlocal drawn
        if move_up:
            sys.stdout.write(f"\x1b[{total_lines}A")
        header = (
            "Select a model (↑/↓ or j/k, Enter to confirm, "
            "1-9 quick select, q/Esc to cancel):"
        )
        sys.stdout.write(f"\r\x1b[K{_c('1', header)}\r\n")
        for i, m in enumerate(display):
            m_id = str(m["id"])
            cache_lbl = "cached" if m["cached"] else "not downloaded"
            size_lbl = _fmt_bytes(int(m["size_bytes"]))
            meta = f"[{m['status']}, {cache_lbl}, {size_lbl}]"
            num = f"{i + 1}." if i < 9 else "  "
            if i == idx:
                line = f"  > {num} {m_id:<{name_width}}  {meta}"
                sys.stdout.write(f"\r\x1b[K{_c('1;36', line)}\r\n")
            else:
                line = f"    {num} {m_id:<{name_width}}  {_c('2', meta)}"
                sys.stdout.write(f"\r\x1b[K{line}\r\n")
        sys.stdout.flush()
        drawn = True

    try:
        tty.setraw(fd)
        sys.stdout.write("\x1b[?25l")
        _render(move_up=False)
        while True:
            key = _read_key(fd)
            if key in ("UP", "k"):
                idx = (idx - 1) % len(display)
                _render(move_up=True)
            elif key in ("DOWN", "j"):
                idx = (idx + 1) % len(display)
                _render(move_up=True)
            elif key == "ENTER":
                return str(display[idx]["id"])
            elif key in ("ESC", "CANCEL", "q"):
                return None
            elif key.isdigit() and 1 <= int(key) <= min(9, len(display)):
                return str(display[int(key) - 1]["id"])
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
        if drawn:
            sys.stdout.write(f"\x1b[{total_lines}A")
            for _ in range(total_lines):
                sys.stdout.write("\r\x1b[K\n")
            sys.stdout.write(f"\x1b[{total_lines}A")
        sys.stdout.write("\x1b[?25h")
        sys.stdout.flush()


SLASH_COMMANDS = (
    "/help",
    "/clear",
    "/retry",
    "/think",
    "/stats",
    "/system",
    "/model",
    "/copy",
    "/save",
    "/exit",
    "/quit",
)


def _setup_readline_completer(model_names_getter) -> None:
    readline.set_completer_delims(" \t\n")
    readline.parse_and_bind("tab: complete")

    def _complete(text: str, state: int) -> str | None:
        buf = readline.get_line_buffer()
        stripped = buf.lstrip()
        if stripped.startswith("/model "):
            options = model_names_getter()
        elif stripped.startswith("/system "):
            options = ["off"]
        elif stripped.startswith("/") and " " not in stripped:
            options = list(SLASH_COMMANDS)
        else:
            options = []
        matches = [opt for opt in options if opt.startswith(text)]
        return matches[state] if state < len(matches) else None

    readline.set_completer(_complete)


def _copy_to_clipboard(text: str) -> str:
    candidates = (
        ["wl-copy"],
        ["xclip", "-selection", "clipboard"],
        ["xsel", "--clipboard", "--input"],
        ["pbcopy"],
    )
    for cmd in candidates:
        if shutil.which(cmd[0]):
            subprocess.run(cmd, input=text.encode("utf-8"), check=True)
            return cmd[0]
    raise RuntimeError(
        "No clipboard tool found (install wl-copy, xclip, xsel, or pbcopy)."
    )


def _save_conversation(
    path_str: str,
    model: str,
    sys_msg: str,
    history: list[dict[str, str]],
) -> Path:
    out_path = Path(path_str).expanduser()
    parts = [f"# llama chat ({model})\n"]
    if sys_msg:
        parts.append(f"## System\n\n{sys_msg}\n")
    for msg in history:
        role = "User" if msg["role"] == "user" else f"Assistant ({model})"
        parts.append(f"## {role}\n\n{msg['content']}\n")
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def _print_completion(shell: str) -> int:
    if shell == "bash":
        print(
            '_llama_complete() {\n'
            '  local cur="${COMP_WORDS[COMP_CWORD]}"\n'
            '  local prev="${COMP_WORDS[COMP_CWORD-1]}"\n'
            '  local cmds="chat list ls ps pull stop completion"\n'
            '  local flags="--system --no-think --temp --stats --url --version --help"\n'
            '  if [[ "$prev" == "completion" ]]; then\n'
            '    COMPREPLY=($(compgen -W "bash zsh fish" -- "$cur"))\n'
            '    return\n'
            '  fi\n'
            '  if [[ "$cur" == -* ]]; then\n'
            '    COMPREPLY=($(compgen -W "$flags" -- "$cur"))\n'
            '    return\n'
            '  fi\n'
            '  local models\n'
            '  models="$(llama _models 2>/dev/null)"\n'
            '  if [[ "$prev" == "pull" || "$prev" == "stop" || "$prev" == "unload" ]]; then\n'
            '    COMPREPLY=($(compgen -W "$models all" -- "$cur"))\n'
            '    return\n'
            '  fi\n'
            '  COMPREPLY=($(compgen -W "$cmds $models" -- "$cur"))\n'
            '}\n'
            'complete -F _llama_complete llama'
        )
        return 0
    if shell == "zsh":
        print(
            '#compdef llama\n'
            '_llama() {\n'
            '  local -a cmds models\n'
            '  cmds=(chat list ls ps pull stop completion)\n'
            '  models=(${(f)"$(llama _models 2>/dev/null)"})\n'
            '  if (( CURRENT == 2 )); then\n'
            '    _describe "command or model" cmds -- models\n'
            '  elif [[ "${words[2]}" == (pull|stop|unload) ]]; then\n'
            '    _describe "model" models -- "(all)"\n'
            '  elif [[ "${words[2]}" == "completion" ]]; then\n'
            '    compadd bash zsh fish\n'
            '  fi\n'
            '}\n'
            'compdef _llama llama'
        )
        return 0
    if shell == "fish":
        print(
            'complete -c llama -f\n'
            'complete -c llama -n "__fish_use_subcommand" -a "chat list ls ps pull stop completion"\n'
            'complete -c llama -n "__fish_use_subcommand" -a "(llama _models 2>/dev/null)"\n'
            'complete -c llama -n "__fish_seen_subcommand_from pull stop unload" -a "(llama _models 2>/dev/null) all"\n'
            'complete -c llama -n "__fish_seen_subcommand_from completion" -a "bash zsh fish"\n'
            'complete -c llama -s s -l system -d "System prompt"\n'
            'complete -c llama -l no-think -d "Disable thinking traces"\n'
            'complete -c llama -s t -l temp -d "Sampling temperature"\n'
            'complete -c llama -l stats -d "Print token/timing stats"\n'
            'complete -c llama -l url -d "Override llama-server URL"\n'
            'complete -c llama -s v -l version -d "Show version"'
        )
        return 0
    print(f"Unsupported shell '{shell}'. Choose bash, zsh, or fish.", file=sys.stderr)
    return 1


def _print_repl_help() -> None:
    print("Commands:")
    print("  /help             Show this help")
    print("  /clear            Clear conversation history")
    print("  /retry            Regenerate the last assistant response")
    print("  /think            Toggle thinking/reasoning output")
    print("  /stats            Toggle token/timing stats display")
    print("  /system [text]    Show, set, or clear ('off') system prompt")
    print("  /model [name]     Switch model (opens selector if no name given)")
    print("  /copy             Copy last response to clipboard")
    print("  /save [path]      Save conversation to Markdown")
    print("  /exit, /quit      Exit chat (or Ctrl+D)")
    print("  Tip: Tab autocompletes commands & models; end a line with '\\' for multi-line.")


def _read_repl_input(model: str) -> str:
    prompt_str = f"{_rl_c('2', model)} {_rl_c('1;36', '>>> ')}"
    cont_str = _rl_c("2", "... ")
    lines: list[str] = []
    while True:
        line = input(cont_str if lines else prompt_str)
        if line.endswith("\\"):
            lines.append(line[:-1])
            continue
        lines.append(line)
        return "\n".join(lines).strip()


def _run_repl(
    model: str,
    system_prompt: str,
    no_think: bool,
    temperature: float | None = None,
    show_stats: bool = True,
) -> int:
    _setup_readline()
    cached_model_ids: list[str] = []
    try:
        cached_model_ids = [str(m["id"]) for m in _display_models(fetch_models())]
    except httpx.HTTPError:
        pass
    _setup_readline_completer(lambda: cached_model_ids)

    think_enabled = not no_think
    sys_msg = system_prompt.strip()
    history: list[dict[str, str]] = []

    meta = (
        f"(thinking: {'on' if think_enabled else 'off'} · "
        f"stats: {'on' if show_stats else 'off'} · "
        "Tab to autocomplete · /help for commands)"
    )
    print(f"Chatting with {model} {_c('2', meta)}")
    try:
        while True:
            try:
                user_input = _read_repl_input(model)
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_input:
                continue
            if user_input in ("/exit", "/quit"):
                break
            if user_input == "/help":
                _print_repl_help()
                continue
            if user_input == "/clear":
                history.clear()
                print("Context cleared.")
                continue
            if user_input == "/think":
                think_enabled = not think_enabled
                print(f"Thinking output: {'on' if think_enabled else 'off'}.")
                continue
            if user_input == "/stats":
                show_stats = not show_stats
                print(f"Stats display: {'on' if show_stats else 'off'}.")
                continue
            if user_input == "/system" or user_input.startswith("/system "):
                arg = user_input[7:].strip()
                if not arg:
                    print(f"System prompt: {sys_msg or '(none)'}")
                elif arg.lower() in ("off", "none", "clear"):
                    sys_msg = ""
                    print("System prompt cleared.")
                else:
                    sys_msg = arg
                    print("System prompt updated.")
                continue
            if user_input == "/copy":
                last_reply = next(
                    (m["content"] for m in reversed(history) if m["role"] == "assistant"),
                    "",
                )
                if not last_reply:
                    print("No assistant response to copy yet.")
                    continue
                try:
                    _copy_to_clipboard(last_reply)
                    print(f"Copied last response ({len(last_reply)} chars).")
                except Exception as exc:
                    print(f"Error: {exc}", file=sys.stderr)
                continue
            if user_input == "/save" or user_input.startswith("/save "):
                if not history:
                    print("Nothing to save yet.")
                    continue
                target_path = user_input[5:].strip() or f"llama-chat-{model}.md"
                try:
                    saved = _save_conversation(target_path, model, sys_msg, history)
                    print(f"Saved {len(history)} messages to {saved}.")
                except OSError as exc:
                    print(f"Error: {exc}", file=sys.stderr)
                continue
            if user_input == "/model" or user_input.startswith("/model "):
                query = user_input[6:].strip()
                try:
                    models = fetch_models()
                    cached_model_ids = [str(m["id"]) for m in _display_models(models)]
                    if not query:
                        new_model = _select_model(models, current=model) or ""
                    else:
                        new_model = _resolve_model(query, models) or ""
                except httpx.HTTPError as exc:
                    print(_conn_error(exc), file=sys.stderr)
                    continue
                except Exception as exc:
                    print(f"Error: {exc}", file=sys.stderr)
                    continue
                if not new_model:
                    continue
                if new_model == model:
                    print(f"Already using {model}.")
                    continue
                try:
                    _prepare_model_if_needed(new_model)
                    model = new_model
                    print(f"Switched to {model}.")
                except Exception as exc:
                    print(f"Error: {exc}", file=sys.stderr)
                continue

            if user_input == "/retry":
                if not history:
                    print("Nothing to retry.")
                    continue
                if history[-1]["role"] == "assistant":
                    history.pop()
                if not history or history[-1]["role"] != "user":
                    print("Nothing to retry.")
                    continue
            else:
                history.append({"role": "user", "content": user_input})

            req_messages = (
                [{"role": "system", "content": sys_msg}] + history
                if sys_msg
                else list(history)
            )
            try:
                reply = stream_chat(
                    model,
                    req_messages,
                    no_think=not think_enabled,
                    temperature=temperature,
                    show_stats=show_stats,
                )
                history.append({"role": "assistant", "content": reply})
            except KeyboardInterrupt:
                print("\n[interrupted]")
                if user_input != "/retry":
                    history.pop()
            except httpx.HTTPError as exc:
                print(_conn_error(exc), file=sys.stderr)
                if user_input != "/retry":
                    history.pop()
            except Exception as exc:
                print(f"Error: {exc}", file=sys.stderr)
                if user_input != "/retry":
                    history.pop()
    finally:
        _save_readline()
    return 0


def main() -> int:
    global BASE_URL
    parser = argparse.ArgumentParser(
        prog="llama",
        description="Simple Ollama-like CLI for llama-server router mode.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  llama list                     List models, status, and cache size\n"
            "  llama chat                     Pick a model interactively\n"
            "  llama 4b --no-think \"Hello\"    One-shot prompt (substring match)\n"
            "  cat err.log | llama 9b \"Fix\"   Pipe stdin with a prompt\n"
            "  llama pull all                 Pre-download uncached presets\n"
            "  llama stop all                 Unload active models from VRAM\n"
            "  llama completion bash          Print bash completion script"
        ),
    )
    parser.add_argument(
        "model",
        nargs="?",
        help="Model name/substring, 'chat', 'list'/'ls', 'ps', 'pull', 'stop', or 'completion'",
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="Optional one-shot prompt or subcommand target",
    )
    parser.add_argument(
        "-s",
        "--system",
        default="",
        help="System prompt for one-shot or interactive chat",
    )
    parser.add_argument(
        "--no-think",
        action="store_true",
        help="Disable model thinking/reasoning output",
    )
    parser.add_argument(
        "-t",
        "--temp",
        type=float,
        default=None,
        help="Sampling temperature (optional)",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print token/timing stats to stderr after one-shot generation",
    )
    parser.add_argument(
        "--url",
        default="",
        help="Override llama-server URL (default: $LLAMA_SERVER_URL or http://127.0.0.1:8080)",
    )
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    args = parser.parse_args()

    if args.url:
        BASE_URL = args.url.strip().rstrip("/")

    if not args.model or args.model in ("list", "ls"):
        return list_models()

    if args.model == "ps":
        return ps_models()

    if args.model == "pull":
        if len(args.prompt) > 1:
            print("Usage: llama pull [model|all]", file=sys.stderr)
            return 1
        return pull_models(args.prompt[0] if args.prompt else None)

    if args.model in ("stop", "unload"):
        if len(args.prompt) > 1:
            print("Usage: llama stop [model|all]", file=sys.stderr)
            return 1
        return stop_models(args.prompt[0] if args.prompt else None)

    if args.model == "_models":
        try:
            for m in _display_models(fetch_models()):
                print(m["id"])
        except Exception:
            pass
        return 0

    if args.model == "completion":
        if len(args.prompt) != 1:
            print("Usage: llama completion <bash|zsh|fish>", file=sys.stderr)
            return 1
        return _print_completion(args.prompt[0])

    if args.model == "chat":
        try:
            chosen = _select_model(fetch_models())
        except httpx.HTTPError as exc:
            print(_conn_error(exc), file=sys.stderr)
            return 1
        if not chosen:
            return 0
        try:
            _prepare_model_if_needed(chosen)
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        return _run_repl(chosen, args.system, args.no_think, args.temp)

    try:
        resolved = _resolve_model(args.model, fetch_models())
    except httpx.HTTPError as exc:
        print(_conn_error(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not resolved:
        return 0

    try:
        _prepare_model_if_needed(resolved)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    stdin_text = ""
    if not sys.stdin.isatty():
        stdin_text = sys.stdin.read().strip()

    prompt_text = " ".join(args.prompt).strip()
    if prompt_text and stdin_text:
        one_shot = f"{prompt_text}\n\n{stdin_text}"
    else:
        one_shot = prompt_text or stdin_text

    if one_shot:
        messages: list[dict[str, str]] = []
        if args.system.strip():
            messages.append({"role": "system", "content": args.system.strip()})
        messages.append({"role": "user", "content": one_shot})
        try:
            stream_chat(
                resolved,
                messages,
                no_think=args.no_think,
                temperature=args.temp,
                show_stats=args.stats,
            )
            return 0
        except httpx.HTTPError as exc:
            print(_conn_error(exc), file=sys.stderr)
            return 1
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    return _run_repl(resolved, args.system, args.no_think, args.temp)


if __name__ == "__main__":
    raise SystemExit(main())
