"""Interactive REPL modes for embedding and reranker models."""

import math
from pathlib import Path
import readline
import sys

import httpx

from .client import decide_systemone, embed_texts, rerank_documents
from .config import conn_error
from .repl import save_readline, setup_readline
from .ui import c, rl_c

SPECIALIZED_COMMANDS = (
    "/help",
    "/add",
    "/load",
    "/docs",
    "/clear",
    "/top",
    "/exit",
    "/quit",
)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _setup_simple_completer(commands: tuple[str, ...]) -> None:
    readline.set_completer_delims(" \t\n")
    readline.parse_and_bind("tab: complete")

    def _complete(text: str, state: int) -> str | None:
        buf = readline.get_line_buffer().lstrip()
        if not buf.startswith("/") or " " in buf:
            return None
        matches = [cmd for cmd in commands if cmd.startswith(text)]
        return matches[state] if state < len(matches) else None

    readline.set_completer(_complete)


def _load_lines(path_str: str) -> list[str]:
    path = Path(path_str).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _print_help(mode: str) -> None:
    print("Commands:")
    print("  /help             Show this help")
    print("  /add <text>       Add a document/snippet to the session corpus")
    print("  /load <path>      Load non-empty lines from a file into the corpus")
    print("  /docs             List items in the current corpus")
    print("  /clear            Clear the corpus")
    print("  /top <n|all>      Set max results displayed")
    print("  /exit, /quit      Exit (or Ctrl+D)")
    if mode == "embed":
        print("  Tip: type 'A | B' to compare two texts directly by cosine similarity.")
    else:
        print("  Tip: type any query to rerank all corpus documents live.")


def run_embed_repl(model: str) -> int:
    setup_readline()
    _setup_simple_completer(SPECIALIZED_COMMANDS)
    corpus: list[tuple[str, list[float]]] = []
    top_n = 5
    prompt_str = f"{rl_c('2', model)} {rl_c('1;35', 'embed> ')}"

    print(
        f"Embedding mode with {model} "
        f"{c('2', '(type A | B to compare, /add to build corpus, /help for commands)')}"
    )
    try:
        while True:
            try:
                user_input = input(prompt_str).strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_input:
                continue
            if user_input in ("/exit", "/quit"):
                break
            if user_input == "/help":
                _print_help("embed")
                continue
            if user_input == "/clear":
                corpus.clear()
                print("Corpus cleared.")
                continue
            if user_input == "/docs":
                if not corpus:
                    print("Corpus is empty.")
                    continue
                for i, (text, _) in enumerate(corpus, start=1):
                    print(f"{i:>2}. {text}")
                continue
            if user_input == "/top" or user_input.startswith("/top "):
                arg = user_input[4:].strip().lower()
                if arg in ("all", "0"):
                    top_n = 0
                    print("Top results: all.")
                elif arg.isdigit() and int(arg) > 0:
                    top_n = int(arg)
                    print(f"Top results: {top_n}.")
                else:
                    print(f"Top results: {top_n or 'all'} (usage: /top <n|all>).")
                continue
            if user_input.startswith("/add "):
                text = user_input[5:].strip()
                if not text:
                    print("Usage: /add <text>")
                    continue
                try:
                    vec = embed_texts(model, [text])[0]
                    corpus.append((text, vec))
                    print(f"Added (#{len(corpus)}, dim={len(vec)}).")
                except httpx.HTTPError as exc:
                    print(conn_error(exc), file=sys.stderr)
                except Exception as exc:
                    print(f"Error: {exc}", file=sys.stderr)
                continue
            if user_input.startswith("/load "):
                path_str = user_input[6:].strip()
                try:
                    lines = _load_lines(path_str)
                    if not lines:
                        print("No non-empty lines found.")
                        continue
                    vecs = embed_texts(model, lines)
                    corpus.extend(zip(lines, vecs))
                    print(f"Loaded {len(lines)} items (total: {len(corpus)}, dim={len(vecs[0])}).")
                except httpx.HTTPError as exc:
                    print(conn_error(exc), file=sys.stderr)
                except Exception as exc:
                    print(f"Error: {exc}", file=sys.stderr)
                continue

            try:
                if " | " in user_input:
                    left, right = [p.strip() for p in user_input.split(" | ", 1)]
                    if not left or not right:
                        print("Usage: <text A> | <text B>")
                        continue
                    vecs = embed_texts(model, [left, right])
                    sim = _cosine_similarity(vecs[0], vecs[1])
                    print(f"cosine similarity: {c('36', f'{sim:+.4f}')}  {c('2', f'(dim={len(vecs[0])})')}")
                elif corpus:
                    qvec = embed_texts(model, [user_input])[0]
                    scored = [
                        (_cosine_similarity(qvec, vec), text) for text, vec in corpus
                    ]
                    scored.sort(key=lambda item: item[0], reverse=True)
                    shown = scored[:top_n] if top_n > 0 else scored
                    for rank, (sim, text) in enumerate(shown, start=1):
                        print(f"{rank:>2}. {c('36', f'{sim:+.4f}')}  {text}")
                else:
                    vec = embed_texts(model, [user_input])[0]
                    norm = math.sqrt(sum(x * x for x in vec))
                    head = ", ".join(f"{x:.3f}" for x in vec[:6])
                    print(f"dim={len(vec)} · norm={norm:.4f} · head=[{head}, ...]")
                    print(c("2", "Tip: /add <text> to search a corpus, or type 'A | B' to compare."))
            except httpx.HTTPError as exc:
                print(conn_error(exc), file=sys.stderr)
            except Exception as exc:
                print(f"Error: {exc}", file=sys.stderr)
    finally:
        save_readline()
    return 0


def run_rerank_repl(model: str, top_n: int | None = None) -> int:
    setup_readline()
    _setup_simple_completer(SPECIALIZED_COMMANDS)
    docs: list[str] = []
    limit = top_n if (top_n is not None and top_n > 0) else 0
    prompt_str = f"{rl_c('2', model)} {rl_c('1;35', 'rerank> ')}"

    print(
        f"Rerank mode with {model} "
        f"{c('2', '(/add or /load docs, then type queries, /help for commands)')}"
    )
    try:
        while True:
            try:
                user_input = input(prompt_str).strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_input:
                continue
            if user_input in ("/exit", "/quit"):
                break
            if user_input == "/help":
                _print_help("rerank")
                continue
            if user_input == "/clear":
                docs.clear()
                print("Corpus cleared.")
                continue
            if user_input == "/docs":
                if not docs:
                    print("Corpus is empty.")
                    continue
                for i, doc in enumerate(docs, start=1):
                    print(f"{i:>2}. {doc}")
                continue
            if user_input == "/top" or user_input.startswith("/top "):
                arg = user_input[4:].strip().lower()
                if arg in ("all", "0"):
                    limit = 0
                    print("Top results: all.")
                elif arg.isdigit() and int(arg) > 0:
                    limit = int(arg)
                    print(f"Top results: {limit}.")
                else:
                    print(f"Top results: {limit or 'all'} (usage: /top <n|all>).")
                continue
            if user_input.startswith("/add "):
                text = user_input[5:].strip()
                if not text:
                    print("Usage: /add <text>")
                    continue
                docs.append(text)
                print(f"Added (#{len(docs)}).")
                continue
            if user_input.startswith("/load "):
                path_str = user_input[6:].strip()
                try:
                    lines = _load_lines(path_str)
                    if not lines:
                        print("No non-empty lines found.")
                        continue
                    docs.extend(lines)
                    print(f"Loaded {len(lines)} documents (total: {len(docs)}).")
                except Exception as exc:
                    print(f"Error: {exc}", file=sys.stderr)
                continue

            if not docs:
                print(c("2", "Corpus is empty. Use /add <text> or /load <file> first."))
                continue
            try:
                results = rerank_documents(
                    model, user_input, docs, top_n=(limit if limit > 0 else None)
                )
                for rank, item in enumerate(results, start=1):
                    score = float(item["relevance_score"])
                    preview = str(item["document"]).replace("\n", " ")
                    print(f"{rank:>2}. {c('36', f'{score:+.4f}')}  {preview}")
            except httpx.HTTPError as exc:
                print(conn_error(exc), file=sys.stderr)
            except Exception as exc:
                print(f"Error: {exc}", file=sys.stderr)
    finally:
        save_readline()
    return 0


DECISION_COMMANDS = (
    "/help",
    "/choices",
    "/mode",
    "/instructions",
    "/exit",
    "/quit",
)


def run_decision_repl(
    model: str,
    initial_choices: list[str] | None = None,
) -> int:
    setup_readline()
    _setup_simple_completer(DECISION_COMMANDS)
    choices = [c_item.strip() for c_item in (initial_choices or ["yes", "no"]) if c_item.strip()]
    if len(choices) < 2:
        choices = ["yes", "no"]
    mode = "choice"
    instructions = ""
    prompt_str = f"{rl_c('2', model)} {rl_c('1;35', 'decide> ')}"

    print(
        f"Decision mode with {model} "
        f"{c('2', f'(mode={mode}, choices={','.join(choices)}, /help for commands)')}"
    )
    try:
        while True:
            try:
                user_input = input(prompt_str).strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_input:
                continue
            if user_input in ("/exit", "/quit"):
                break
            if user_input == "/help":
                print("Commands:")
                print("  /help                  Show this help")
                print("  /choices a,b,c         Set allowed choices for choice mode")
                print("  /mode choice|noul      Switch between multi-choice and yes/no probability")
                print("  /instructions <t|off>  Set or clear custom question instructions")
                print("  /exit, /quit           Exit (or Ctrl+D)")
                continue
            if user_input == "/choices" or user_input.startswith("/choices "):
                arg = user_input[8:].strip()
                if not arg:
                    print(f"Choices: {', '.join(choices)}")
                    continue
                new_choices = [item.strip() for item in arg.split(",") if item.strip()]
                if len(new_choices) < 2:
                    print("Error: provide at least 2 comma-separated choices.", file=sys.stderr)
                    continue
                choices = new_choices
                mode = "choice"
                print(f"Choices updated: {', '.join(choices)}")
                continue
            if user_input == "/mode" or user_input.startswith("/mode "):
                arg = user_input[5:].strip().lower()
                if arg in ("choice", "noul"):
                    mode = arg
                    print(f"Mode: {mode}.")
                else:
                    print(f"Mode: {mode} (usage: /mode choice|noul).")
                continue
            if user_input == "/instructions" or user_input.startswith("/instructions "):
                arg = user_input[13:].strip()
                if not arg:
                    print(f"Instructions: {instructions or '(default)'}")
                elif arg.lower() in ("off", "none", "clear"):
                    instructions = ""
                    print("Instructions cleared.")
                else:
                    instructions = arg
                    print("Instructions updated.")
                continue

            try:
                res = decide_systemone(
                    model,
                    user_input,
                    choices=choices,
                    instructions=instructions,
                    noul=(mode == "noul"),
                )
                if mode == "noul":
                    p = float(res["noul"])
                    print(f"{c('36', f'{p:.4f}')} {c('2', f'({p * 100:.1f}%)')}")
                else:
                    winner = str(res["choice"])
                    probs = dict(res.get("probabilities") or {})
                    ordered = sorted(probs.items(), key=lambda kv: float(kv[1]), reverse=True)
                    prob_line = "  ".join(f"{k}: {float(v) * 100:.1f}%" for k, v in ordered)
                    print(winner)
                    if prob_line:
                        print(c("2", prob_line))
            except httpx.HTTPError as exc:
                print(conn_error(exc), file=sys.stderr)
            except Exception as exc:
                print(f"Error: {exc}", file=sys.stderr)
    finally:
        save_readline()
    return 0
