# AGENTS.md

## Project Overview
`llama-router-cli` is a modular, Ollama-like terminal CLI (`llama`) for `llama.cpp`'s `llama-server` router mode (`/v1/models`, `/v1/chat/completions`, `/models/load`, `/models/unload`).

## Architecture & Layout
- `llama_router_cli/__init__.py`: Package version (`__version__`).
- `llama_router_cli/config.py`: URL configuration, env vars (`LLAMA_SERVER_URL`, `HF_HUB_CACHE`/`HF_HOME`, `XDG_CACHE_HOME`), and HF cache/size helpers.
- `llama_router_cli/ui.py`: TTY-aware ANSI styling, table rendering, and `termios`/`tty` interactive model selector.
- `llama_router_cli/audio.py`: Stdlib-only attachment classification (`image`/`audio`/`text`), WAV/MP3 base64 encoding (with `ffmpeg` conversion fallback), and microphone recording (`pw-record`/`arecord`/`ffmpeg`).
- `llama_router_cli/client.py`: `httpx`-based router API client, capability detection (`chat`, `vision`, `audio`, `embed`, `rerank`, `decision`), model resolution, download progress, SSE streaming (`stream_chat`, `complete_text`), multimodal image/audio/file attachments, `transcribe_audio`, `find_audio_model`, `count_tokens` (`/tokenize`), `build_response_format`, `embed_texts`, `rerank_documents`, `decide_choice`, and `decide_systemone` (`/v1/systemone`).
- `llama_router_cli/repl.py`: Interactive chat REPL, `readline` history/Tab completion (commands, models, paths), `/image`, `/audio`, `/mic`, `/file`, `/copy`, `/save`, `/load`, `/undo`, `/retry`, `/tokens`, `/stats`, `/think`, `/system`, `/model`.
- `llama_router_cli/specialized_repl.py`: Interactive REPL modes for `embed` (corpus search + `A | B` cosine similarity), `rerank` (live query scoring), and `decision` (`/v1/systemone` choice & noul).
- `llama_router_cli/completion.py`: `bash`, `zsh`, and `fish` completion script generators.
- `llama_router_cli/cli.py`: `argparse` entry point and subcommands (`lazy`-imports `client`/`repl`/`completion` so `--help`, `--version`, and `completion` skip `httpx`).
- `llama_router_cli/__main__.py`: Enables `python -m llama_router_cli`.
- `pyproject.toml`: PEP 621 `setuptools` package metadata exposing `llama = "llama_router_cli.cli:main"`.
- `README.md`, `LICENSE` (MIT), `.gitignore`.

## Local Setup & Single Source of Truth
- Locally, `/home/beda/.local/bin/llama` executes `python -m llama_router_cli` against this repository so edits here take effect immediately in the terminal.
- Runtime dependencies are strictly Python 3.11+ stdlib and `httpx` (no extra third-party packages).

## Verification Commands
```bash
python3 -m py_compile llama_router_cli/*.py
llama --version
llama list
llama 4b --no-think --stats "Reply with OK"
echo "Reply with OK" | llama 4b --no-think
```

## Conventions
- Keep dependencies strictly acyclic (`config` <- `ui` <- `audio` <- `client` <- `repl` <- `cli`) and avoid importing `httpx` on non-network paths (`--help`, `--version`, `completion`).
- Keep zero external dependencies beyond `httpx`.
- Respect `NO_COLOR` and `isatty()` so piped/non-TTY stdout never emits ANSI escapes or box-drawing chrome.
- Always restore `termios` state in `finally:` blocks when using raw terminal mode.
