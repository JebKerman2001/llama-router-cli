"""Interactive REPL with readline history and Tab completion."""

from pathlib import Path
import readline
import shutil
import subprocess
import sys

import httpx

from .client import (
    build_user_content,
    fetch_models,
    prepare_model_if_needed,
    resolve_model,
    stream_chat,
)
from .config import HISTORY_FILE, conn_error
from .ui import c, display_models, rl_c, select_model

SLASH_COMMANDS = (
    "/help",
    "/clear",
    "/retry",
    "/think",
    "/stats",
    "/system",
    "/model",
    "/image",
    "/copy",
    "/save",
    "/exit",
    "/quit",
)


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


def setup_readline_completer(model_names_getter) -> None:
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
    history: list[dict[str, str]],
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
            body = "\n".join(text_parts) + " [image attached]"
        else:
            body = str(content)
        parts.append(f"## {role}\n\n{body}\n")
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def print_repl_help() -> None:
    print("Commands:")
    print("  /help             Show this help")
    print("  /clear            Clear conversation history")
    print("  /retry            Regenerate the last assistant response")
    print("  /think            Toggle thinking/reasoning output")
    print("  /stats            Toggle token/timing stats display")
    print("  /system [text]    Show, set, or clear ('off') system prompt")
    print("  /model [name]     Switch model (opens selector if no name given)")
    print("  /image <path> [p] Attach image to next message (or send immediately)")
    print("  /copy             Copy last response to clipboard")
    print("  /save [path]      Save conversation to Markdown")
    print("  /exit, /quit      Exit chat (or Ctrl+D)")
    print(
        "  Tip: Tab autocompletes commands & models; end a line with '\\' for multi-line."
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
    cached_model_ids: list[str] = []
    try:
        cached_model_ids = [str(m["id"]) for m in display_models(fetch_models())]
    except httpx.HTTPError:
        pass
    setup_readline_completer(lambda: cached_model_ids)

    think_enabled = not no_think
    sys_msg = system_prompt.strip()
    history: list[dict[str, object]] = []
    pending_images: list[str] = []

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
            if user_input == "/model" or user_input.startswith("/model "):
                query = user_input[6:].strip()
                try:
                    models = fetch_models()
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
                if pending_images:
                    try:
                        content = build_user_content(user_input, pending_images)
                    except Exception as exc:
                        print(f"Error: {exc}", file=sys.stderr)
                        pending_images.clear()
                        continue
                    pending_images.clear()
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
