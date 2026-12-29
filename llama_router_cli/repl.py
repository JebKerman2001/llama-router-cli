"""Interactive REPL with readline history and Tab completion."""

from pathlib import Path
import re
import readline
import shutil
import subprocess
import sys

import httpx

from .audio import classify_attachment, record_microphone
from .client import (
    build_user_content,
    count_tokens,
    fetch_models,
    find_audio_model,
    prepare_model_if_needed,
    resolve_model,
    stream_chat,
    transcribe_audio,
)
from .config import HISTORY_FILE, conn_error
from .ui import c, display_models, rl_c, select_model

SLASH_COMMANDS = (
    "/help",
    "/clear",
    "/undo",
    "/retry",
    "/tokens",
    "/think",
    "/stats",
    "/system",
    "/model",
    "/image",
    "/audio",
    "/mic",
    "/file",
    "/copy",
    "/save",
    "/load",
    "/exit",
    "/quit",
)

_PATH_PREFIXES = ("/image ", "/audio ", "/file ", "/load ", "/save ")


def setup_readline() -> None:
    try:
        if HISTORY_FILE.exists():
            readline.read_history_file(HISTORY_FILE)
        readline.set_history_length(500)
    except OSError:
        pass


def save_readline() -> None:
    try:
        HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        readline.write_history_file(HISTORY_FILE)
    except OSError:
        pass


def _complete_path(text: str) -> list[str]:
    expanded = Path(text).expanduser() if text else Path(".")
    if text.endswith("/") or (expanded.is_dir() and text in ("", ".", "..", "~")):
        base_dir = expanded
        prefix = ""
        display_base = text
    else:
        base_dir = expanded.parent if text else Path(".")
        prefix = expanded.name
        if "/" in text:
            display_base = text.rsplit("/", 1)[0] + "/"
        else:
            display_base = ""
    if not base_dir.is_dir():
        return []
    matches: list[str] = []
    try:
        for entry in sorted(base_dir.iterdir(), key=lambda p: p.name):
            if entry.name.startswith(prefix):
                if entry.name.startswith(".") and not prefix.startswith("."):
                    continue
                suffix = "/" if entry.is_dir() else ""
                matches.append(f"{display_base}{entry.name}{suffix}")
    except OSError:
        return []
    return matches


def setup_readline_completer(model_names_getter) -> None:
    readline.set_completer_delims(" \t\n")
    readline.parse_and_bind("tab: complete")

    def _complete(text: str, state: int) -> str | None:
        buf = readline.get_line_buffer()
        stripped = buf.lstrip()
        if any(stripped.startswith(p) for p in _PATH_PREFIXES):
            matches = _complete_path(text)
            return matches[state] if state < len(matches) else None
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


def copy_to_clipboard(text: str) -> str:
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


def save_conversation(
    path_str: str,
    model: str,
    sys_msg: str,
    history: list[dict[str, object]],
) -> Path:
    out_path = Path(path_str).expanduser()
    parts = [f"# llama chat ({model})\n"]
    if sys_msg:
        parts.append(f"## System\n\n{sys_msg}\n")
    for msg in history:
        role = "User" if msg["role"] == "user" else f"Assistant ({model})"
        content = msg["content"]
        if isinstance(content, list):
            text_parts = [
                str(p.get("text", ""))
                for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            ]
            tags: list[str] = []
            for p in content:
                if not isinstance(p, dict):
                    continue
                if p.get("type") == "image_url":
                    tags.append("[image attached]")
                elif p.get("type") == "input_audio":
                    tags.append("[audio attached]")
            body = "\n".join(text_parts)
            if tags:
                body = f"{body} {' '.join(tags)}".strip()
        else:
            body = str(content)
        parts.append(f"## {role}\n\n{body}\n")
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


_SECTION_RE = re.compile(r"^##\s+(System|User|Assistant)(?:\s+\(.*\))?\s*$")


def load_conversation(path_str: str) -> tuple[str, list[dict[str, object]]]:
    src = Path(path_str).expanduser()
    if not src.is_file():
        raise FileNotFoundError(f"File not found: {src}")
    lines = src.read_text(encoding="utf-8").splitlines()
    sys_msg = ""
    history: list[dict[str, object]] = []
    cur_role: str | None = None
    cur_lines: list[str] = []

    def _flush() -> None:
        nonlocal sys_msg
        if cur_role is None:
            return
        body = "\n".join(cur_lines).strip()
        if not body:
            return
        if cur_role == "system":
            sys_msg = body
        else:
            history.append({"role": cur_role, "content": body})

    for line in lines:
        match = _SECTION_RE.match(line)
        if match:
            _flush()
            cur_role = match.group(1).lower()
            cur_lines = []
        elif cur_role is not None:
            cur_lines.append(line)
    _flush()

    if not history:
        raise RuntimeError(f"No conversation messages found in {src}.")
    return sys_msg, history


def _message_text(content: object) -> str:
    if isinstance(content, list):
        return "\n".join(
            str(p.get("text", ""))
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        )
    return str(content)


def print_repl_help() -> None:
    print("Commands:")
    print("  /help             Show this help")
    print("  /clear            Clear conversation history")
    print("  /undo             Remove the last turn from history")
    print("  /retry            Regenerate the last assistant response")
    print("  /tokens           Show current conversation token usage")
    print("  /think            Toggle thinking/reasoning output")
    print("  /stats            Toggle token/timing stats display")
    print("  /system [text]    Show, set, or clear ('off') system prompt")
    print("  /model [name]     Switch model (opens selector if no name given)")
    print("  /image <path> [p] Attach image to next message (or send immediately)")
    print("  /audio <path> [p] Attach audio to next message (or send immediately)")
    print("  /mic [prompt]     Record from microphone and send (or transcribe)")
    print("  /file <path> [p]  Attach text/code, image, or audio file")
    print("  /copy             Copy last response to clipboard")
    print("  /save [path]      Save conversation to Markdown")
    print("  /load <path>      Load a saved Markdown conversation")
    print("  /exit, /quit      Exit chat (or Ctrl+D)")
    print(
        "  Tip: Tab autocompletes commands, models & paths; end a line with '\\' for multi-line."
    )


def read_repl_input(model: str) -> str:
    prompt_str = f"{rl_c('2', model)} {rl_c('1;36', '>>> ')}"
    cont_str = rl_c("2", "... ")
    lines: list[str] = []
    while True:
        line = input(cont_str if lines else prompt_str)
        if line.endswith("\\"):
            lines.append(line[:-1])
            continue
        lines.append(line)
        return "\n".join(lines).strip()


def run_repl(
    model: str,
    system_prompt: str,
    no_think: bool,
    temperature: float | None = None,
    show_stats: bool = True,
) -> int:
    setup_readline()
    cached_models: list[dict[str, object]] = []
    cached_model_ids: list[str] = []
    try:
        cached_models = fetch_models()
        cached_model_ids = [str(m["id"]) for m in display_models(cached_models)]
    except httpx.HTTPError:
        pass
    setup_readline_completer(lambda: cached_model_ids)

    think_enabled = not no_think
    sys_msg = system_prompt.strip()
    history: list[dict[str, object]] = []
    pending_images: list[str] = []
    pending_audio: list[str] = []
    pending_files: list[str] = []
    temp_audio_paths: list[Path] = []

    meta = (
        f"(thinking: {'on' if think_enabled else 'off'} · "
        f"stats: {'on' if show_stats else 'off'} · "
        "Tab to autocomplete · /help for commands)"
    )
    print(f"Chatting with {model} {c('2', meta)}")
    try:
        while True:
            try:
                user_input = read_repl_input(model)
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_input:
                continue
            if user_input in ("/exit", "/quit"):
                break
            if user_input == "/help":
                print_repl_help()
                continue
            if user_input == "/clear":
                history.clear()
                print("Context cleared.")
                continue
            if user_input == "/undo":
                if not history:
                    print("Nothing to undo.")
                    continue
                if history[-1]["role"] == "assistant":
                    history.pop()
                if history and history[-1]["role"] == "user":
                    history.pop()
                print(f"Undid last turn ({len(history)} messages remaining).")
                continue
            if user_input == "/tokens":
                parts_text: list[str] = []
                if sys_msg:
                    parts_text.append(sys_msg)
                for msg in history:
                    parts_text.append(_message_text(msg["content"]))
                combined_text = "\n\n".join(p for p in parts_text if p)
                if not combined_text:
                    print("Tokens: 0")
                    continue
                try:
                    n_tok = count_tokens(model, combined_text)
                    info = next((m for m in cached_models if m["id"] == model), None)
                    ctx_len = int(info["context_length"]) if (info and info.get("context_length")) else 0
                    if ctx_len > 0:
                        pct = (n_tok / ctx_len) * 100.0
                        print(f"Tokens: {n_tok} / {ctx_len} ({pct:.1f}%)")
                    else:
                        print(f"Tokens: {n_tok}")
                except httpx.HTTPError as exc:
                    print(conn_error(exc), file=sys.stderr)
                except Exception as exc:
                    print(f"Error: {exc}", file=sys.stderr)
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
                    (
                        m["content"]
                        for m in reversed(history)
                        if m["role"] == "assistant"
                    ),
                    "",
                )
                if not last_reply:
                    print("No assistant response to copy yet.")
                    continue
                try:
                    copy_to_clipboard(last_reply)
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
                    saved = save_conversation(target_path, model, sys_msg, history)
                    print(f"Saved {len(history)} messages to {saved}.")
                except OSError as exc:
                    print(f"Error: {exc}", file=sys.stderr)
                continue
            if user_input == "/load" or user_input.startswith("/load "):
                target_path = user_input[5:].strip()
                if not target_path:
                    print("Usage: /load <path>")
                    continue
                try:
                    loaded_sys, loaded_history = load_conversation(target_path)
                    if loaded_sys:
                        sys_msg = loaded_sys
                    history = loaded_history
                    print(f"Loaded {len(history)} messages from {target_path}.")
                except Exception as exc:
                    print(f"Error: {exc}", file=sys.stderr)
                continue
            if user_input == "/image" or user_input.startswith("/image "):
                rest = user_input[6:].strip()
                if not rest:
                    print("Usage: /image <path> [prompt]")
                    continue
                parts = rest.split(None, 1)
                img_path = Path(parts[0]).expanduser()
                if not img_path.is_file():
                    print(f"Error: Image file not found: {img_path}", file=sys.stderr)
                    continue
                if len(parts) == 1:
                    pending_images.append(str(img_path))
                    print(f"Attached image: {img_path} (will send with next message).")
                    continue
                pending_images.append(str(img_path))
                user_input = parts[1].strip()
            elif user_input == "/audio" or user_input.startswith("/audio "):
                rest = user_input[6:].strip()
                if not rest:
                    print("Usage: /audio <path> [prompt]")
                    continue
                parts = rest.split(None, 1)
                aud_path = Path(parts[0]).expanduser()
                if not aud_path.is_file():
                    print(f"Error: Audio file not found: {aud_path}", file=sys.stderr)
                    continue
                if len(parts) == 1:
                    pending_audio.append(str(aud_path))
                    print(f"Attached audio: {aud_path} (will send with next message).")
                    continue
                pending_audio.append(str(aud_path))
                user_input = parts[1].strip()
            elif user_input == "/file" or user_input.startswith("/file "):
                rest = user_input[5:].strip()
                if not rest:
                    print("Usage: /file <path> [prompt]")
                    continue
                parts = rest.split(None, 1)
                file_path = Path(parts[0]).expanduser()
                if not file_path.is_file():
                    print(f"Error: File not found: {file_path}", file=sys.stderr)
                    continue
                kind = classify_attachment(file_path)
                if kind == "image":
                    pending_images.append(str(file_path))
                elif kind == "audio":
                    pending_audio.append(str(file_path))
                else:
                    pending_files.append(str(file_path))
                if len(parts) == 1:
                    print(f"Attached {kind}: {file_path} (will send with next message).")
                    continue
                user_input = parts[1].strip()
            elif user_input == "/mic" or user_input.startswith("/mic "):
                prompt_part = user_input[4:].strip()
                try:
                    wav_path = record_microphone()
                except Exception as exc:
                    print(f"Error: {exc}", file=sys.stderr)
                    continue
                info = next((m for m in cached_models if m["id"] == model), None)
                if info is None:
                    try:
                        cached_models = fetch_models()
                        info = next((m for m in cached_models if m["id"] == model), None)
                    except httpx.HTTPError:
                        pass
                caps = (info.get("capabilities") or []) if info else []
                if "audio" in caps:
                    pending_audio.append(str(wav_path))
                    temp_audio_paths.append(wav_path)
                    user_input = prompt_part or "Listen to this audio and respond."
                else:
                    try:
                        models_now = cached_models or fetch_models()
                        audio_model = find_audio_model(models_now)
                        if not audio_model:
                            continue
                        prepare_model_if_needed(audio_model)
                        transcript = transcribe_audio(
                            audio_model, str(wav_path), stream=False
                        )
                        if not transcript:
                            print("No speech detected.", file=sys.stderr)
                            continue
                        print(
                            c("2", f"[transcribed via {audio_model}]: {transcript}", sys.stderr),
                            file=sys.stderr,
                        )
                        user_input = (
                            f"{prompt_part}\n\n{transcript}"
                            if prompt_part
                            else transcript
                        )
                    except httpx.HTTPError as exc:
                        print(conn_error(exc), file=sys.stderr)
                        continue
                    except Exception as exc:
                        print(f"Error: {exc}", file=sys.stderr)
                        continue
                    finally:
                        wav_path.unlink(missing_ok=True)
            if user_input == "/model" or user_input.startswith("/model "):
                query = user_input[6:].strip()
                try:
                    models = fetch_models()
                    cached_models = models
                    chat_models = [
                        m
                        for m in display_models(models)
                        if "chat" in (m.get("capabilities") or ["chat"])
                    ]
                    cached_model_ids = [str(m["id"]) for m in chat_models]
                    if not query:
                        new_model = (
                            select_model(
                                chat_models or display_models(models),
                                current=model,
                                filter_display=False,
                            )
                            or ""
                        )
                    else:
                        new_model = resolve_model(query, models, capability="chat") or ""
                except httpx.HTTPError as exc:
                    print(conn_error(exc), file=sys.stderr)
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
                    prepare_model_if_needed(new_model)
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
                if pending_images or pending_audio or pending_files:
                    try:
                        content = build_user_content(
                            user_input,
                            pending_images,
                            pending_audio,
                            pending_files,
                        )
                    except Exception as exc:
                        print(f"Error: {exc}", file=sys.stderr)
                        continue
                    finally:
                        pending_images.clear()
                        pending_audio.clear()
                        pending_files.clear()
                        for tmp_path in temp_audio_paths:
                            tmp_path.unlink(missing_ok=True)
                        temp_audio_paths.clear()
                    history.append({"role": "user", "content": content})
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
                print(conn_error(exc), file=sys.stderr)
                if user_input != "/retry":
                    history.pop()
            except Exception as exc:
                print(f"Error: {exc}", file=sys.stderr)
                if user_input != "/retry":
                    history.pop()
    finally:
        save_readline()
    return 0
