"""CLI entry point and subcommands (with lazy httpx imports)."""

import argparse
import sys

from . import __version__
from .config import conn_error, get_base_url, set_base_url
from .ui import display_models, print_table, select_model


def list_models() -> int:
    import httpx
    from .client import fetch_models

    try:
        models = fetch_models()
    except httpx.HTTPError as exc:
        print(conn_error(exc), file=sys.stderr)
        return 1

    print(f"Models on {get_base_url()}:")
    print_table(display_models(models))
    print("\nUsage:")
    print("  llama chat [-s SYSTEM] [--no-think]      Pick a model from a menu")
    print(
        "  llama <model> [-s SYSTEM] [--no-think]   Interactive chat (supports substrings)"
    )
    print("  llama <model> \"<prompt>\"                 One-shot prompt (or pipe stdin)")
    print("  llama ps                                 Show loaded/loading models")
    print("  llama pull [model|all]                   Pre-download model(s) into cache")
    print("  llama stop [model|all]                   Unload model(s) to free VRAM")
    print("  llama completion <bash|zsh|fish>         Print shell completion script")
    return 0


def ps_models() -> int:
    import httpx
    from .client import fetch_models

    try:
        models = fetch_models()
    except httpx.HTTPError as exc:
        print(conn_error(exc), file=sys.stderr)
        return 1

    active = [
        m for m in display_models(models) if m["status"] in ("loaded", "loading")
    ]
    if not active:
        print("No models currently loaded.")
        return 0
    print_table(active)
    return 0


def stop_models(target: str | None) -> int:
    import httpx
    from .client import fetch_models, resolve_model, unload_model

    try:
        models = fetch_models()
        active = [
            m for m in display_models(models) if m["status"] in ("loaded", "loading")
        ]
        if target is None:
            if not active:
                print("No models currently loaded.")
                return 0
            if not (sys.stdin.isatty() and sys.stdout.isatty()):
                print("Usage: llama stop <model|all>", file=sys.stderr)
                return 1
            chosen = select_model(active, filter_display=False)
            if not chosen:
                return 0
            unload_model(chosen)
            print(f"Unloaded {chosen}.")
            return 0

        if target == "all":
            if not active:
                print("No models currently loaded.")
                return 0
            for m in active:
                model_id = str(m["id"])
                unload_model(model_id)
                print(f"Unloaded {model_id}.")
            return 0

        resolved = resolve_model(target, models)
        if not resolved:
            return 0
        unload_model(resolved)
        print(f"Unloaded {resolved}.")
        return 0
    except httpx.HTTPError as exc:
        print(conn_error(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def pull_models(target: str | None) -> int:
    import httpx
    from .client import ensure_model_ready, fetch_models, resolve_model

    try:
        models = fetch_models()
        uncached = [
            m
            for m in display_models(models)
            if m["source"] == "preset" and not m["cached"]
        ]
        if target is None:
            if not uncached:
                print("All preset models are already cached.")
                return 0
            if not (sys.stdin.isatty() and sys.stdout.isatty()):
                print("Usage: llama pull <model|all>", file=sys.stderr)
                return 1
            chosen = select_model(uncached, filter_display=False)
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

        resolved = resolve_model(target, models)
        if not resolved:
            return 0
        ensure_model_ready(resolved, unload_after=True)
        return 0
    except httpx.HTTPError as exc:
        print(conn_error(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def main() -> int:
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
        set_base_url(args.url)

    if args.model == "completion":
        from .completion import print_completion

        if len(args.prompt) != 1:
            print("Usage: llama completion <bash|zsh|fish>", file=sys.stderr)
            return 1
        return print_completion(args.prompt[0])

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
        from .client import fetch_models

        try:
            for m in display_models(fetch_models()):
                print(m["id"])
        except Exception:
            pass
        return 0

    import httpx
    from .client import (
        fetch_models,
        prepare_model_if_needed,
        resolve_model,
        stream_chat,
    )
    from .repl import run_repl

    if args.model == "chat":
        try:
            chosen = select_model(fetch_models())
        except httpx.HTTPError as exc:
            print(conn_error(exc), file=sys.stderr)
            return 1
        if not chosen:
            return 0
        try:
            prepare_model_if_needed(chosen)
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        return run_repl(chosen, args.system, args.no_think, args.temp)

    try:
        resolved = resolve_model(args.model, fetch_models())
    except httpx.HTTPError as exc:
        print(conn_error(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not resolved:
        return 0

    try:
        prepare_model_if_needed(resolved)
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
            print(conn_error(exc), file=sys.stderr)
            return 1
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    return run_repl(resolved, args.system, args.no_think, args.temp)
