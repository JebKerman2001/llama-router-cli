# AGENTS.md

## Project Overview
`llama-router-cli` is a single-module, Ollama-like terminal CLI (`llama`) for `llama.cpp`'s `llama-server` router mode (`/v1/models`, `/v1/chat/completions`, `/models/load`, `/models/unload`).

## Architecture & Layout
- `llama_router_cli.py`: Complete CLI, interactive model selector (`termios`/`tty`), `readline` REPL with Tab completion, streaming SSE client, and shell completion generator.
- `pyproject.toml`: PEP 621 `setuptools` package metadata exposing `llama = "llama_router_cli:main"`.
- `README.md`, `LICENSE` (MIT), `.gitignore`.

## Local Setup & Single Source of Truth
- Locally, `/home/beda/.local/bin/llama` is linked/wrapped to this repository so edits here take effect immediately in the terminal.
- Runtime dependencies are strictly Python 3.11+ stdlib and `httpx` (no extra third-party packages).

## Verification Commands
```bash
python3 -m py_compile llama_router_cli.py
llama --version
llama list
llama 4b --no-think --stats "Reply with OK"
echo "Reply with OK" | llama 4b --no-think
```

## Conventions
- Keep all functionality in `llama_router_cli.py` with zero external dependencies beyond `httpx`.
- Respect `NO_COLOR` and `isatty()` so piped/non-TTY stdout never emits ANSI escapes or box-drawing chrome.
- Always restore `termios` state in `finally:` blocks when using raw terminal mode.
