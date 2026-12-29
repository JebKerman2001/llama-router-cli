"""HTTP client for llama-server router endpoints."""

import base64
import json
import mimetypes
from pathlib import Path
import sys
import threading
import time

import httpx

from .audio import encode_audio_file
from .config import (
    conn_error,
    dir_bytes,
    extract_hf_repo,
    fmt_bytes,
    get_base_url,
    hf_blobs_dir,
    hf_is_cached,
)
from .ui import c, display_models, select_model, use_color


def _detect_capabilities(m: dict[str, object], args_list: list[str]) -> list[str]:
    if "--embedding" in args_list or "--embeddings" in args_list:
        return ["embed"]
    if "--rerank" in args_list or "--reranking" in args_list:
        return ["rerank"]
    tags = [str(t).lower() for t in (m.get("tags") or [])] if isinstance(m.get("tags"), list) else []
    if "decision" in tags or "systemone" in tags:
        return ["decision"]
    caps = ["chat"]
    arch = m.get("architecture")
    modalities = (arch.get("input_modalities") or []) if isinstance(arch, dict) else []
    sidecars = m.get("sidecars") or []
    if "image" in modalities or (isinstance(sidecars, list) and "mmproj" in sidecars):
        caps.append("vision")
    if "audio" in modalities:
        caps.append("audio")
    return caps


def fetch_models() -> list[dict[str, object]]:
    resp = httpx.get(f"{get_base_url()}/v1/models", timeout=10.0)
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
        hf_repo = extract_hf_repo(args_list)
        cached = (
            source == "cache"
            or (hf_repo in cache_ids)
            or hf_is_cached(hf_repo if isinstance(hf_repo, str) else None)
        )
        blobs_dir = hf_blobs_dir(hf_repo if isinstance(hf_repo, str) else None)
        arch = m.get("architecture") if isinstance(m.get("architecture"), dict) else {}
        models.append(
            {
                "id": m.get("id") or "",
                "status": status_val,
                "source": source,
                "hf_repo": hf_repo,
                "cached": cached,
                "size_bytes": dir_bytes(blobs_dir),
                "capabilities": _detect_capabilities(m, args_list),
                "context_length": m.get("context_length"),
                "input_modalities": list(arch.get("input_modalities") or []),
                "output_modalities": list(arch.get("output_modalities") or []),
                "sidecars": list(m.get("sidecars") or []),
                "tags": list(m.get("tags") or []),
                "aliases": list(m.get("aliases") or []),
            }
        )
    return models


def build_user_content(
    text: str,
    image_paths: list[str] | None = None,
    audio_paths: list[str] | None = None,
    text_files: list[str] | None = None,
) -> str | list[dict[str, object]]:
    combined = text
    if text_files:
        blocks: list[str] = []
        for raw_path in text_files:
            file_path = Path(raw_path).expanduser()
            if not file_path.is_file():
                raise RuntimeError(f"File not found: {file_path}")
            content = file_path.read_text(encoding="utf-8", errors="replace")
            blocks.append(f"--- {file_path.name} ---\n```\n{content}\n```")
        attachments_text = "\n\n".join(blocks)
        combined = f"{combined}\n\n{attachments_text}" if combined else attachments_text

    if not image_paths and not audio_paths:
        return combined

    parts: list[dict[str, object]] = [{"type": "text", "text": combined}]
    for raw_path in image_paths or []:
        img_path = Path(raw_path).expanduser()
        if not img_path.is_file():
            raise RuntimeError(f"Image file not found: {img_path}")
        mime, _ = mimetypes.guess_type(img_path.name)
        if not mime or not mime.startswith("image/"):
            mime = "image/png"
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        parts.append(
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
        )
    for raw_path in audio_paths or []:
        b64, fmt = encode_audio_file(raw_path)
        parts.append(
            {"type": "input_audio", "input_audio": {"data": b64, "format": fmt}}
        )
    return parts


def build_response_format(
    json_mode: bool = False, schema_arg: str = ""
) -> dict[str, object] | None:
    if schema_arg.strip():
        raw = schema_arg.strip()
        candidate = Path(raw).expanduser()
        if candidate.is_file():
            raw = candidate.read_text(encoding="utf-8")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid JSON schema: {exc}") from exc
        if not isinstance(parsed, dict):
            raise RuntimeError("JSON schema must be a JSON object.")
        return {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": parsed},
        }
    if json_mode:
        return {"type": "json_object"}
    return None


def resolve_model(
    query: str,
    models: list[dict[str, object]],
    capability: str | None = None,
) -> str | None:
    display = display_models(models)
    if capability:
        filtered = [m for m in display if capability in (m.get("capabilities") or [])]
        if filtered:
            display = filtered
    exact = next((m for m in display if m["id"] == query), None)
    if exact:
        return str(exact["id"])

    q = query.lower()
    matches = [m for m in display if q in str(m["id"]).lower()]
    if not matches and capability:
        all_display = display_models(models)
        exact = next((m for m in all_display if m["id"] == query), None)
        if exact:
            return str(exact["id"])
        matches = [m for m in all_display if q in str(m["id"]).lower()]
    if not matches:
        raise RuntimeError(f"Unknown model '{query}'. Run 'llama list' to see presets.")
    if len(matches) == 1:
        return str(matches[0]["id"])
    if sys.stdin.isatty() and sys.stdout.isatty():
        return select_model(matches, filter_display=False)
    names = ", ".join(str(m["id"]) for m in matches)
    raise RuntimeError(f"Ambiguous model '{query}'; matches: {names}")


def unload_model(model: str) -> None:
    resp = httpx.post(
        f"{get_base_url()}/models/unload", json={"model": model}, timeout=15.0
    )
    if resp.status_code >= 400:
        raise RuntimeError(
            f"Failed to unload '{model}': HTTP {resp.status_code}: {resp.text}"
        )


def ensure_model_ready(model: str, unload_after: bool = False) -> None:
    models = fetch_models()
    info = next((m for m in models if m["id"] == model), None)
    if info is None:
        raise RuntimeError(f"Unknown model '{model}'. Run 'llama list' to see presets.")

    if info["status"] == "loaded":
        if unload_after:
            unload_model(model)
        else:
            print(f"Model '{model}' is already loaded.", file=sys.stderr)
        return

    blobs_dir = hf_blobs_dir(
        info["hf_repo"] if isinstance(info["hf_repo"], str) else None
    )
    load_error: list[str] = []

    def _trigger_load() -> None:
        try:
            with httpx.Client(timeout=None) as client:
                resp = client.post(
                    f"{get_base_url()}/models/load", json={"model": model}
                )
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
    prev_bytes = dir_bytes(blobs_dir)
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
            cur_bytes = dir_bytes(blobs_dir)
            dt = max(now - prev_time, 0.001)
            rate_mb_s = max(cur_bytes - prev_bytes, 0) / dt / (1024**2)
            prev_bytes = cur_bytes
            prev_time = now

            if status == "loading":
                saw_loading = True

            msg = (
                f"\rDownloading/loading {model}... "
                f"{fmt_bytes(cur_bytes, empty='0.0 MB')} ({rate_mb_s:.1f} MB/s) [{status}]"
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
        unload_model(model)


def prepare_model_if_needed(model: str) -> None:
    try:
        models = fetch_models()
    except httpx.HTTPError as exc:
        raise RuntimeError(conn_error(exc)) from exc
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


def stream_chat(
    model: str,
    messages: list[dict[str, object]],
    no_think: bool = False,
    temperature: float | None = None,
    show_stats: bool = False,
    response_format: dict[str, object] | None = None,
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
    if response_format is not None:
        payload["response_format"] = response_format

    content_parts: list[str] = []
    in_thinking = False
    think_at_line_start = True
    use_ansi = use_color(sys.stdout)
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
            sys.stderr.write(
                f"\r{c('2', f'{frames[i % len(frames)]} Waiting for {model}...', sys.stderr)}"
            )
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
                "POST", f"{get_base_url()}/v1/chat/completions", json=payload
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
                                sys.stdout.write(
                                    "\033[2m┌─ thinking\033[0m\n\033[2m│ \033[3m"
                                )
                            in_thinking = True
                        if use_ansi:
                            sys.stdout.write(
                                think.replace("\n", "\033[0m\n\033[2m│ \033[3m")
                            )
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
                                sys.stdout.write(
                                    f"\033[0m{prefix}\033[2m└─ response\033[0m\n"
                                )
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
            tps = (
                tok_per_sec
                if tok_per_sec is not None
                else (completion_tokens / elapsed)
            )
            summary = f"[{completion_tokens} tokens · {tps:.1f} tok/s · {elapsed:.1f}s]"
        else:
            summary = f"[{elapsed:.1f}s]"
        print(c("2", summary, sys.stderr), file=sys.stderr)

    return "".join(content_parts)


def embed_texts(model: str, texts: list[str]) -> list[list[float]]:
    payload: dict[str, object] = {"model": model, "input": texts}
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(f"{get_base_url()}/v1/embeddings", json=payload)
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text.strip()}")
        data = resp.json().get("data") or []
    ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
    return [list(item.get("embedding") or []) for item in ordered]


def rerank_documents(
    model: str,
    query: str,
    documents: list[str],
    top_n: int | None = None,
) -> list[dict[str, object]]:
    payload: dict[str, object] = {
        "model": model,
        "query": query,
        "documents": documents,
    }
    if top_n is not None and top_n > 0:
        payload["top_n"] = top_n
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(f"{get_base_url()}/v1/rerank", json=payload)
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text.strip()}")
        results = resp.json().get("results") or []
    enriched: list[dict[str, object]] = []
    for item in results:
        idx = int(item.get("index", 0))
        score = float(item.get("relevance_score", 0.0))
        doc = documents[idx] if 0 <= idx < len(documents) else ""
        enriched.append({"index": idx, "relevance_score": score, "document": doc})
    enriched.sort(key=lambda r: float(r["relevance_score"]), reverse=True)
    return enriched


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def decide_choice(
    model: str,
    prompt: str,
    choices: list[str],
    system: str = "",
) -> dict[str, str]:
    messages: list[dict[str, str]] = []
    base_sys = (
        "Classify the user's input into exactly one of the allowed choices "
        "and provide a brief one-sentence reason."
    )
    messages.append(
        {"role": "system", "content": f"{system.strip()}\n\n{base_sys}" if system.strip() else base_sys}
    )
    messages.append({"role": "user", "content": prompt})

    schema = {
        "type": "object",
        "properties": {
            "choice": {"type": "string", "enum": choices},
            "reason": {"type": "string"},
        },
        "required": ["choice", "reason"],
        "additionalProperties": False,
    }
    payload: dict[str, object] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "decision", "schema": schema},
        },
    }
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(f"{get_base_url()}/v1/chat/completions", json=payload)
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text.strip()}")
        data = resp.json()
    choice_obj = (data.get("choices") or [{}])[0]
    content = str((choice_obj.get("message") or {}).get("content") or "").strip()
    parsed = json.loads(_strip_json_fences(content))
    return {
        "choice": str(parsed.get("choice", "")),
        "reason": str(parsed.get("reason", "")),
    }


def decide_systemone(
    model: str,
    state_text: str,
    choices: list[str] | None = None,
    instructions: str = "",
    noul: bool = False,
) -> dict[str, object]:
    if noul:
        question: dict[str, object] = {
            "type": "noul",
            "instructions": instructions.strip() or state_text,
        }
    else:
        clean_choices = choices or ["yes", "no"]
        question = {
            "type": "choice",
            "instructions": instructions.strip() or "Classify the input into the best matching choice.",
            "criteria": {item: item for item in clean_choices},
        }
    payload: dict[str, object] = {
        "model": model,
        "state": {"text": state_text},
        "questions": {"q": question},
    }
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(f"{get_base_url()}/v1/systemone", json=payload)
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text.strip()}")
        data = resp.json()
    ans = ((data.get("answers") or {}).get("q") or {})
    if noul:
        return {"type": "noul", "noul": float(ans.get("noul", 0.0))}
    probs = {str(k): float(v) for k, v in (ans.get("probabilities") or {}).items()}
    return {
        "type": "choice",
        "choice": str(ans.get("choice", "")),
        "probabilities": probs,
        "confidence": float(ans.get("confidence", 0.0)),
    }


def complete_text(
    model: str,
    prompt: str,
    max_tokens: int | None = None,
    temperature: float | None = None,
    suffix: str | None = None,
) -> str:
    if suffix is not None:
        endpoint = "/infill"
        payload: dict[str, object] = {
            "model": model,
            "input_prefix": prompt,
            "input_suffix": suffix,
            "stream": True,
        }
        if max_tokens is not None:
            payload["n_predict"] = max_tokens
    else:
        endpoint = "/v1/completions"
        payload = {"model": model, "prompt": prompt, "stream": True}
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
    if temperature is not None:
        payload["temperature"] = temperature

    parts: list[str] = []
    with httpx.Client(timeout=None) as client:
        with client.stream("POST", f"{get_base_url()}{endpoint}", json=payload) as resp:
            if resp.status_code >= 400:
                body = resp.read().decode("utf-8", errors="ignore")
                raise RuntimeError(f"HTTP {resp.status_code}: {body}")
            for line in resp.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                raw = line[6:]
                if raw == "[DONE]":
                    break
                chunk = json.loads(raw)
                text = ""
                if suffix is not None:
                    text = str(chunk.get("content") or "")
                else:
                    choices = chunk.get("choices") or []
                    if choices:
                        text = str(choices[0].get("text") or "")
                if text:
                    sys.stdout.write(text)
                    sys.stdout.flush()
                    parts.append(text)
    sys.stdout.write("\n")
    sys.stdout.flush()
    return "".join(parts)


def find_audio_model(
    models: list[dict[str, object]], query: str | None = None
) -> str | None:
    if query:
        return resolve_model(query, models, capability="audio")
    audio_models = [
        m for m in display_models(models) if "audio" in (m.get("capabilities") or [])
    ]
    if not audio_models:
        raise RuntimeError(
            "No audio-capable model found on llama-server. Run 'llama list' to check models."
        )
    if len(audio_models) == 1:
        return str(audio_models[0]["id"])
    if sys.stdin.isatty() and sys.stdout.isatty():
        return select_model(audio_models, filter_display=False)
    names = ", ".join(str(m["id"]) for m in audio_models)
    raise RuntimeError(f"Multiple audio-capable models available; specify one: {names}")


def transcribe_audio(
    model: str,
    audio_path: str,
    language: str = "",
    prompt: str = "",
    stream: bool = True,
    show_stats: bool = False,
) -> str:
    instruction = (
        "Transcribe the speech in this audio accurately. "
        "Output only the transcription text without commentary."
    )
    if language.strip():
        instruction += f" Language: {language.strip()}."
    if prompt.strip():
        instruction += f" {prompt.strip()}"

    content = build_user_content(instruction, audio_paths=[audio_path])
    messages: list[dict[str, object]] = [{"role": "user", "content": content}]
    if stream:
        return stream_chat(
            model,
            messages,
            no_think=True,
            temperature=0.0,
            show_stats=show_stats,
        )

    payload: dict[str, object] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    with httpx.Client(timeout=None) as client:
        resp = client.post(f"{get_base_url()}/v1/chat/completions", json=payload)
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text.strip()}")
        data = resp.json()
    choice_obj = (data.get("choices") or [{}])[0]
    return str((choice_obj.get("message") or {}).get("content") or "").strip()


def count_tokens(model: str, text: str) -> int:
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(
            f"{get_base_url()}/tokenize",
            json={"model": model, "content": text},
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text.strip()}")
        return len(resp.json().get("tokens") or [])
