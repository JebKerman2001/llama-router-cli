"""Audio encoding, attachment classification, and microphone recording (stdlib-only)."""

import base64
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".opus", ".flac", ".m4a", ".aac", ".webm"}


def classify_attachment(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in AUDIO_EXTENSIONS:
        return "audio"
    return "text"


def encode_audio_file(raw_path: str) -> tuple[str, str]:
    src = Path(raw_path).expanduser()
    if not src.is_file():
        raise RuntimeError(f"Audio file not found: {src}")

    suffix = src.suffix.lower()
    if suffix in (".wav", ".mp3"):
        fmt = suffix[1:]
        return base64.b64encode(src.read_bytes()).decode("ascii"), fmt

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            f"Unsupported audio format '{suffix or 'unknown'}' without ffmpeg. "
            "Provide a .wav/.mp3 file or install ffmpeg."
        )

    tmp_file = tempfile.NamedTemporaryFile(
        prefix="llama-audio-", suffix=".wav", delete=False
    )
    tmp_path = Path(tmp_file.name)
    tmp_file.close()
    try:
        proc = subprocess.run(
            [
                ffmpeg,
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(src),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-f",
                "wav",
                str(tmp_path),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            err = proc.stderr.strip() or f"exit code {proc.returncode}"
            raise RuntimeError(f"Failed to convert audio '{src}': {err}")
        return base64.b64encode(tmp_path.read_bytes()).decode("ascii"), "wav"
    finally:
        tmp_path.unlink(missing_ok=True)


def _pick_recorder(out_path: Path) -> list[str]:
    if shutil.which("pw-record"):
        return [
            "pw-record",
            "--rate",
            "16000",
            "--channels",
            "1",
            "--format",
            "s16",
            str(out_path),
        ]
    if shutil.which("arecord"):
        return [
            "arecord",
            "-q",
            "-f",
            "S16_LE",
            "-r",
            "16000",
            "-c",
            "1",
            "-t",
            "wav",
            str(out_path),
        ]
    if shutil.which("ffmpeg"):
        return [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "pulse",
            "-i",
            "default",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-y",
            str(out_path),
        ]
    raise RuntimeError(
        "No audio recorder found (install pw-record, arecord, or ffmpeg)."
    )


def record_microphone(duration: float | None = None) -> Path:
    tmp_file = tempfile.NamedTemporaryFile(
        prefix="llama-mic-", suffix=".wav", delete=False
    )
    out_path = Path(tmp_file.name)
    tmp_file.close()

    cmd = _pick_recorder(out_path)
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        out_path.unlink(missing_ok=True)
        raise

    try:
        if duration is not None and duration > 0:
            print(
                f"Recording for {duration:.1f}s (Ctrl+C to stop early)...",
                file=sys.stderr,
                flush=True,
            )
            try:
                proc.wait(timeout=duration)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                pass
        else:
            print(
                "Recording from microphone... press Enter (or Ctrl+C) to stop.",
                file=sys.stderr,
                flush=True,
            )
            try:
                input()
            except (EOFError, KeyboardInterrupt):
                pass
    finally:
        if proc.poll() is None:
            try:
                proc.send_signal(signal.SIGINT)
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            except ProcessLookupError:
                pass

    if not out_path.is_file() or out_path.stat().st_size <= 44:
        out_path.unlink(missing_ok=True)
        raise RuntimeError("Recorded audio is empty.")
    return out_path
