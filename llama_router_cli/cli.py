"""CLI entry point and subcommands (with lazy httpx imports)."""

import argparse
import json
from pathlib import Path
import sys

from . import __version__
from .config import conn_error, fmt_bytes, get_base_url, set_base_url
from .ui import c, display_models, print_table, select_model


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


def _launch_interactive(
    resolved: str,
    models: list[dict[str, object]],
    args: argparse.Namespace,
) -> int:
    info = next((m for m in models if m["id"] == resolved), None)
    caps = (info.get("capabilities") or ["chat"]) if info else ["chat"]
    if "embed" in caps:
        from .specialized_repl import run_embed_repl

        return run_embed_repl(resolved)
    if "rerank" in caps:
        from .specialized_repl import run_rerank_repl

        return run_rerank_repl(resolved, top_n=args.top_n)
    if "decision" in caps:
        from .specialized_repl import run_decision_repl

        init_choices = (
            [item.strip() for item in args.choices.split(",") if item.strip()]
            if args.choices
            else None
        )
        return run_decision_repl(resolved, initial_choices=init_choices)
    from .repl import run_repl

    return run_repl(resolved, args.system, args.no_think, args.temp)


def cmd_info(args: argparse.Namespace) -> int:
    import httpx
    from .client import fetch_models, resolve_model

    if not args.prompt:
        print("Usage: llama info <model> [--json]", file=sys.stderr)
        return 1
    try:
        models = fetch_models()
        resolved = resolve_model(args.prompt[0], models)
        if not resolved:
            return 0
        info = next((m for m in models if m["id"] == resolved), None)
        if info is None:
            print(f"Error: Model '{resolved}' not found.", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(info, indent=2))
            return 0
        caps = ", ".join(str(x) for x in (info.get("capabilities") or ["chat"]))
        in_mod = ", ".join(str(x) for x in (info.get("input_modalities") or []))
        out_mod = ", ".join(str(x) for x in (info.get("output_modalities") or []))
        sidecars = ", ".join(str(x) for x in (info.get("sidecars") or []))
        tags = ", ".join(str(x) for x in (info.get("tags") or []))
        aliases = ", ".join(str(x) for x in (info.get("aliases") or []))
        rows = [
            ("ID", str(info["id"])),
            ("Source", str(info["source"])),
            ("Status", str(info["status"])),
            ("Capabilities", caps),
            ("Input", in_mod or "-"),
            ("Output", out_mod or "-"),
            ("Context", str(info.get("context_length") or "-")),
            ("HF repo", str(info.get("hf_repo") or "-")),
            ("Cache", "cached" if info.get("cached") else "not downloaded"),
            ("Disk size", fmt_bytes(int(info.get("size_bytes") or 0))),
            ("Sidecars", sidecars or "-"),
        ]
        if tags:
            rows.append(("Tags", tags))
        if aliases:
            rows.append(("Aliases", aliases))
        width = max(len(k) for k, _ in rows)
        for k, v in rows:
            print(f"  {c('2', f'{k:<{width}}')}  {v}")
        return 0
    except httpx.HTTPError as exc:
        print(conn_error(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def cmd_transcribe(args: argparse.Namespace) -> int:
    import httpx
    from .audio import record_microphone
    from .client import (
        fetch_models,
        find_audio_model,
        prepare_model_if_needed,
        transcribe_audio,
    )

    try:
        models = fetch_models()
        if args.mic:
            model_q = args.prompt[0] if args.prompt else None
            resolved = find_audio_model(models, model_q)
            if not resolved:
                return 0
            prepare_model_if_needed(resolved)
            wav_path = record_microphone(duration=args.duration)
            try:
                transcribe_audio(
                    resolved,
                    str(wav_path),
                    language=args.lang,
                    stream=True,
                    show_stats=args.stats,
                )
                return 0
            finally:
                wav_path.unlink(missing_ok=True)

        if not args.prompt:
            print(
                "Usage: llama transcribe [model] <audio-file> [prompt...] | llama transcribe --mic [model]",
                file=sys.stderr,
            )
            return 1

        first = Path(args.prompt[0]).expanduser()
        if len(args.prompt) == 1 or first.is_file():
            model_q = None
            audio_file = args.prompt[0]
            extra_prompt = " ".join(args.prompt[1:]).strip()
        else:
            model_q = args.prompt[0]
            audio_file = args.prompt[1]
            extra_prompt = " ".join(args.prompt[2:]).strip()

        resolved = find_audio_model(models, model_q)
        if not resolved:
            return 0
        prepare_model_if_needed(resolved)
        transcribe_audio(
            resolved,
            audio_file,
            language=args.lang,
            prompt=extra_prompt,
            stream=True,
            show_stats=args.stats,
        )
        return 0
    except httpx.HTTPError as exc:
        print(conn_error(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def cmd_embed(args: argparse.Namespace) -> int:
    import httpx
    from .client import embed_texts, fetch_models, prepare_model_if_needed, resolve_model

    if not args.prompt:
        print("Usage: llama embed <model> [text...]", file=sys.stderr)
        return 1
    query, *texts = args.prompt
    if not texts and not sys.stdin.isatty():
        texts = [line.strip() for line in sys.stdin.read().splitlines() if line.strip()]
    if not texts and sys.stdin.isatty():
        try:
            resolved = resolve_model(query, fetch_models(), capability="embed")
            if not resolved:
                return 0
            prepare_model_if_needed(resolved)
            from .specialized_repl import run_embed_repl

            return run_embed_repl(resolved)
        except httpx.HTTPError as exc:
            print(conn_error(exc), file=sys.stderr)
            return 1
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    if not texts:
        print("Usage: llama embed <model> <text...> (or pipe lines on stdin)", file=sys.stderr)
        return 1
    try:
        resolved = resolve_model(query, fetch_models(), capability="embed")
        if not resolved:
            return 0
        prepare_model_if_needed(resolved)
        vectors = embed_texts(resolved, texts)
        out = vectors[0] if len(vectors) == 1 and not args.json else vectors
        print(json.dumps(out))
        return 0
    except httpx.HTTPError as exc:
        print(conn_error(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def cmd_rerank(args: argparse.Namespace) -> int:
    import httpx
    from .client import (
        fetch_models,
        prepare_model_if_needed,
        rerank_documents,
        resolve_model,
    )

    if not args.prompt:
        print("Usage: llama rerank <model> [query] [docs...]", file=sys.stderr)
        return 1
    if len(args.prompt) == 1 and sys.stdin.isatty():
        try:
            resolved = resolve_model(args.prompt[0], fetch_models(), capability="rerank")
            if not resolved:
                return 0
            prepare_model_if_needed(resolved)
            from .specialized_repl import run_rerank_repl

            return run_rerank_repl(resolved, top_n=args.top_n)
        except httpx.HTTPError as exc:
            print(conn_error(exc), file=sys.stderr)
            return 1
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    if len(args.prompt) < 2:
        print("Usage: llama rerank <model> <query> [docs...]", file=sys.stderr)
        return 1
    model_q, search_q, *docs = args.prompt
    if not docs and not sys.stdin.isatty():
        docs = [line.strip() for line in sys.stdin.read().splitlines() if line.strip()]
    if not docs:
        print("Usage: llama rerank <model> <query> <doc...> (or pipe lines on stdin)", file=sys.stderr)
        return 1
    try:
        resolved = resolve_model(model_q, fetch_models(), capability="rerank")
        if not resolved:
            return 0
        prepare_model_if_needed(resolved)
        results = rerank_documents(resolved, search_q, docs, top_n=args.top_n)
        if args.json:
            print(json.dumps(results, indent=2))
            return 0
        for rank, item in enumerate(results, start=1):
            score = float(item["relevance_score"])
            doc_preview = str(item["document"]).replace("\n", " ")
            print(f"{rank:>2}. {c('36', f'{score:+.4f}')}  {doc_preview}")
        return 0
    except httpx.HTTPError as exc:
        print(conn_error(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def cmd_decide(args: argparse.Namespace) -> int:
    import httpx
    from .client import (
        decide_choice,
        decide_systemone,
        fetch_models,
        prepare_model_if_needed,
        resolve_model,
    )

    if not args.prompt:
        print("Usage: llama decide <model> [prompt...] [--choices a,b,c]", file=sys.stderr)
        return 1
    model_q, *prompt_parts = args.prompt
    prompt_text = " ".join(prompt_parts).strip()
    choices = [c_item.strip() for c_item in (args.choices or "yes,no").split(",") if c_item.strip()]
    if len(choices) < 2:
        print("Error: --choices must contain at least 2 options.", file=sys.stderr)
        return 1
    if not prompt_text and not sys.stdin.isatty():
        prompt_text = sys.stdin.read().strip()
    if not prompt_text and sys.stdin.isatty():
        try:
            models = fetch_models()
            resolved = resolve_model(model_q, models, capability="decision")
            if not resolved:
                return 0
            prepare_model_if_needed(resolved)
            from .specialized_repl import run_decision_repl

            return run_decision_repl(resolved, initial_choices=choices)
        except httpx.HTTPError as exc:
            print(conn_error(exc), file=sys.stderr)
            return 1
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    if not prompt_text:
        print("Usage: llama decide <model> <prompt...> (or pipe stdin)", file=sys.stderr)
        return 1
    try:
        models = fetch_models()
        resolved = resolve_model(model_q, models, capability="decision")
        if not resolved:
            return 0
        prepare_model_if_needed(resolved)
        info = next((m for m in models if m["id"] == resolved), None)
        caps = (info.get("capabilities") or []) if info else []
        if "decision" in caps:
            result = decide_systemone(
                resolved, prompt_text, choices=choices, instructions=args.system
            )
            if args.json:
                print(json.dumps(result, indent=2))
            else:
                print(result["choice"])
                probs = dict(result.get("probabilities") or {})
                ordered = sorted(probs.items(), key=lambda kv: float(kv[1]), reverse=True)
                if ordered:
                    prob_line = "  ".join(f"{k}: {float(v) * 100:.1f}%" for k, v in ordered)
                    print(c("2", prob_line, sys.stderr), file=sys.stderr)
            return 0
        result = decide_choice(resolved, prompt_text, choices, system=args.system)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(result["choice"])
            if result["reason"]:
                print(c("2", result["reason"], sys.stderr), file=sys.stderr)
        return 0
    except httpx.HTTPError as exc:
        print(conn_error(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def cmd_complete(args: argparse.Namespace, is_infill: bool = False) -> int:
    import httpx
    from .client import complete_text, fetch_models, prepare_model_if_needed, resolve_model

    if not args.prompt:
        name = "infill" if is_infill else "complete"
        print(f"Usage: llama {name} <model> [prompt...]", file=sys.stderr)
        return 1
    model_q, *prompt_parts = args.prompt
    prompt_text = " ".join(prompt_parts)
    if not prompt_text and not sys.stdin.isatty():
        prompt_text = sys.stdin.read()
    if is_infill and args.suffix is None:
        print("Error: llama infill requires --suffix <text>.", file=sys.stderr)
        return 1
    try:
        resolved = resolve_model(model_q, fetch_models(), capability="chat")
        if not resolved:
            return 0
        prepare_model_if_needed(resolved)
        complete_text(
            resolved,
            prompt_text,
            max_tokens=args.max_tokens,
            temperature=args.temp,
            suffix=args.suffix if is_infill else None,
        )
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
            "commands:\n"
            "  llama                                   Open interactive model selector (TTY)\n"
            "  llama chat [-s SYSTEM] [--no-think]     Open interactive model selector\n"
            "  llama list | ls                         List models, types, status, and size\n"
            "  llama ps                                Show loaded/loading models\n"
            "  llama pull [model|all]                  Pre-download model(s) into cache\n"
            "  llama stop [model|all]                  Unload model(s) to free VRAM\n"
            "  llama info <model> [--json]             Show model metadata and capabilities\n"
            "  llama transcribe [model] <file>         Transcribe audio file (alias: stt)\n"
            "  llama transcribe --mic [model]          Record from microphone and transcribe\n"
            "  llama embed <model> [text...]           Embeddings JSON (or interactive REPL)\n"
            "  llama rerank <model> [query] [docs...]  Rerank docs (or interactive REPL)\n"
            "  llama decide <model> <prompt>           Structured choice classification\n"
            "  llama complete <model> [prompt...]      Raw /v1/completions streaming\n"
            "  llama infill <model> <prefix> --suffix  FIM /infill code completion\n"
            "  llama completion <bash|zsh|fish>        Print shell completion script\n"
            "\n"
            "examples:\n"
            "  llama                                   Pick any model interactively\n"
            "  llama 4b -i photo.png \"Describe this\"   Multimodal vision prompt\n"
            "  llama 4b -f app.py \"Find bugs\"          Attach code, text, image, or audio\n"
            "  llama transcribe recording.wav          Speech recognition via audio model\n"
            "  llama transcribe --mic --duration 5     Record 5s from mic and transcribe\n"
            "  llama 4b --json \"Return {ok: true}\"     Structured JSON output\n"
            "  llama info gemma4-12b                   Inspect model details\n"
            "  llama embed embed-gemma \"hello world\"   Compute JSON embedding vector\n"
            "  llama rerank rerank-bge \"q\" \"d1\" \"d2\"   Rerank documents by relevance\n"
            "  llama decide 4b \"Is it a bug?\"          Classify with --choices a,b,c\n"
            "  llama complete 4b \"1, 2, 3,\" -n 10      Raw /v1/completions streaming"
        ),
    )
    parser.add_argument(
        "model",
        nargs="?",
        help="Model name/substring, chat, list, ps, pull, stop, info, transcribe, stt, embed, rerank, decide, complete, infill, completion",
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="Optional prompt or subcommand arguments",
    )
    parser.add_argument(
        "-s",
        "--system",
        default="",
        help="System prompt for chat or decide",
    )
    parser.add_argument(
        "-i",
        "--image",
        action="append",
        default=[],
        help="Attach image file(s) for vision models (repeatable)",
    )
    parser.add_argument(
        "-a",
        "--audio",
        action="append",
        default=[],
        help="Attach audio file(s) for audio-capable models (repeatable)",
    )
    parser.add_argument(
        "-f",
        "--file",
        action="append",
        default=[],
        help="Attach file(s) (text/code, image, or audio) to one-shot prompt (repeatable)",
    )
    parser.add_argument(
        "--mic",
        action="store_true",
        help="Record audio from microphone (for transcribe or one-shot chat)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Recording duration in seconds for --mic",
    )
    parser.add_argument(
        "--lang",
        default="",
        help="Language hint for transcribe",
    )
    parser.add_argument(
        "--schema",
        default="",
        help="JSON Schema file or inline JSON string for structured chat output",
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
        "-n",
        "--max-tokens",
        type=int,
        default=None,
        help="Max tokens for complete/infill",
    )
    parser.add_argument(
        "--choices",
        default="",
        help="Comma-separated choices for decide (default: yes,no)",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=None,
        help="Limit number of results returned by rerank",
    )
    parser.add_argument(
        "--suffix",
        default=None,
        help="Suffix text for infill (FIM)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output raw JSON for info, embed, rerank, decide, or JSON-mode chat",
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

    if args.model in ("list", "ls"):
        return list_models()

    if not args.model and not (sys.stdin.isatty() and sys.stdout.isatty()):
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

    if args.model == "info":
        return cmd_info(args)

    if args.model in ("transcribe", "stt"):
        return cmd_transcribe(args)

    if args.model == "embed":
        return cmd_embed(args)

    if args.model == "rerank":
        return cmd_rerank(args)

    if args.model == "decide":
        return cmd_decide(args)

    if args.model == "complete":
        return cmd_complete(args, is_infill=False)

    if args.model == "infill":
        return cmd_complete(args, is_infill=True)

    if args.model == "_models":
        from .client import fetch_models

        try:
            for m in display_models(fetch_models()):
                print(m["id"])
        except Exception:
            pass
        return 0

    import httpx
    from .audio import classify_attachment, record_microphone
    from .client import (
        build_response_format,
        build_user_content,
        fetch_models,
        prepare_model_if_needed,
        resolve_model,
        stream_chat,
    )
    from .repl import run_repl

    if not args.model or args.model == "chat":
        try:
            models = fetch_models()
            chosen = select_model(models)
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
        return _launch_interactive(chosen, models, args)

    try:
        models = fetch_models()
        resolved = resolve_model(args.model, models)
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

    images = list(args.image)
    audios = list(args.audio)
    text_files: list[str] = []
    for raw_f in args.file:
        kind = classify_attachment(Path(raw_f).expanduser())
        if kind == "image":
            images.append(raw_f)
        elif kind == "audio":
            audios.append(raw_f)
        else:
            text_files.append(raw_f)

    mic_tmp: Path | None = None
    if args.mic:
        try:
            mic_tmp = record_microphone(duration=args.duration)
            audios.append(str(mic_tmp))
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    if one_shot or images or audios or text_files:
        messages: list[dict[str, object]] = []
        if args.system.strip():
            messages.append({"role": "system", "content": args.system.strip()})
        default_prompt = (
            "Listen to this audio and respond."
            if audios and not images
            else "Describe this image."
        )
        try:
            user_content = build_user_content(
                one_shot or default_prompt,
                image_paths=images,
                audio_paths=audios,
                text_files=text_files,
            )
            response_format = build_response_format(args.json, args.schema)
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        finally:
            if mic_tmp is not None:
                mic_tmp.unlink(missing_ok=True)
        messages.append({"role": "user", "content": user_content})
        try:
            stream_chat(
                resolved,
                messages,
                no_think=args.no_think,
                temperature=args.temp,
                show_stats=args.stats,
                response_format=response_format,
            )
            return 0
        except httpx.HTTPError as exc:
            print(conn_error(exc), file=sys.stderr)
            return 1
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    return _launch_interactive(resolved, models, args)
