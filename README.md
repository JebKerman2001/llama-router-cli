# llama-router-cli

An Ollama-like terminal CLI for `llama.cpp`'s `llama-server` router mode.

## Features

- Interactive model selector (`llama chat`) with arrow keys, `j`/`k`, and `1`-`9` quick-select
- Substring model matching (`llama 4b`, `llama gemma`, `llama 27b`)
- Live download progress and automatic pre-download before chatting (`llama pull [model|all]`)
- Model lifecycle and VRAM management (`llama list`, `llama ps`, `llama stop [model|all]`)
- Streaming chat with visual separation between thinking traces and final responses
- Model capability badges (`chat`, `vision`, `embed`, `rerank`) in `llama list` and smart filtering in `llama chat`
- Embeddings (`llama embed` via `/v1/embeddings`)
- Reranking / relevance scoring (`llama rerank` via `/v1/rerank`)
- Structured decision / classification (`llama decide` with `--choices` JSON Schema)
- Multimodal vision attachments (`-i`/`--image` in one-shot chat, `/image` in REPL)
- Raw completions and FIM code infill (`llama complete`, `llama infill`)
- Interactive REPL with `readline` history, Tab autocompletion, multi-line input (`\`), `/image`, `/copy`, `/save`, `/retry`, `/model`, `/think`, `/stats`, and `/system`
- Piped `stdin` support for clean, non-TTY scripting
- Shell completion scripts for `bash`, `zsh`, and `fish` (`llama completion <shell>`)

## Requirements

- Python 3.11+
- `httpx`
- A running `llama-server` instance in router mode (`--models-preset` or `--models-dir`), listening on `http://127.0.0.1:8080` by default

## Installation

```bash
pipx install .
# or
pip install .
```

## Usage

```bash
# Pick any model interactively (chat, embed, or rerank)
llama

# List presets, load state, cache status, and disk size
llama list

# Show all commands and examples
llama -h

# Start interactive chat (supports unambiguous substrings)
llama 4b
llama gemma4-12b -s "Be concise." --no-think

# One-shot prompt and piped stdin
llama 4b --no-think --stats "Explain TCP in two sentences"
git diff | llama 9b "Review this diff"

# Multimodal vision prompt
llama 4b -i photo.png "Describe this image"

# Embeddings (one-shot vector JSON, or interactive corpus/cosine REPL)
llama embed embed-gemma "hello world"
llama embed-gemma

# Reranking / scoring (one-shot, or interactive query REPL)
llama rerank rerank-bge "capital of France" "Berlin" "Paris is the capital of France"
llama rerank-bge

# Structured decision / classification (System One /v1/systemone or chat JSON Schema)
llama decide kev-4b "Crash on startup" --choices bug,feature,question
llama kev-4b

# Raw completions and FIM infill
llama complete 4b "1, 2, 3, 4," -n 10
llama infill 4b "def add(a, b):\n    " --suffix "\nprint(add(1, 2))"

# Pre-download or unload models
llama pull all
llama ps
llama stop all

# Shell autocompletion
source <(llama completion bash)
```

### REPL Commands

- `/help` — Show available commands
- `/clear` — Clear conversation history
- `/retry` — Regenerate the last assistant response
- `/think` — Toggle thinking/reasoning output
- `/stats` — Toggle token/timing stats display
- `/system [text]` — Show, set, or clear (`off`) the system prompt
- `/model [name]` — Switch model (opens selector if no name is given)
- `/image <path> [prompt]` — Attach an image to the next message (or send immediately)
- `/copy` — Copy the last assistant response to the clipboard
- `/save [path]` — Save the conversation to a Markdown file
- `/exit`, `/quit` — Exit chat

## Environment Variables

- `LLAMA_SERVER_URL` — `llama-server` base URL (default: `http://127.0.0.1:8080`, overridable via `--url`)
- `HF_HUB_CACHE` / `HF_HOME` — Hugging Face cache directory used to display download progress and sizes
- `XDG_CACHE_HOME` — Directory for `llama_cli_history`
- `NO_COLOR` — Disable ANSI color/box formatting
