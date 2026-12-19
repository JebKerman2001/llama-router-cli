"""Terminal styling, tables, and interactive model selector."""

import os
import select
import sys
import termios
import tty

from .config import fmt_bytes


def use_color(stream=None) -> bool:
    target = stream or sys.stdout
    return (
        not os.environ.get("NO_COLOR")
        and hasattr(target, "isatty")
        and target.isatty()
    )


def c(code: str, text: str, stream=None) -> str:
    if not use_color(stream):
        return text
    return f"\033[{code}m{text}\033[0m"


def rl_c(code: str, text: str) -> str:
    if not use_color(sys.stdout):
        return text
    return f"\x01\033[{code}m\x02{text}\x01\033[0m\x02"


def display_models(models: list[dict[str, object]]) -> list[dict[str, object]]:
    preset_hf_repos = {
        m["hf_repo"] for m in models if m["source"] == "preset" and m["hf_repo"]
    }
    return [
        m
        for m in models
        if m["source"] == "preset"
        or (m["source"] == "cache" and m["id"] not in preset_hf_repos)
    ]


def style_status(status: str) -> str:
    if status == "loaded":
        return c("32", status)
    if status == "loading":
        return c("33", status)
    return c("2", status)


def print_table(rows: list[dict[str, object]]) -> None:
    headers = ("MODEL", "TYPE", "STATUS", "CACHE", "SIZE")
    raw_rows = [
        (
            str(m["id"]),
            ",".join(str(x) for x in (m.get("capabilities") or ["chat"])),
            str(m["status"]),
            "cached" if m["cached"] else "not downloaded",
            fmt_bytes(int(m["size_bytes"])),
        )
        for m in rows
    ]
    widths = [
        max([len(headers[i])] + [len(r[i]) for r in raw_rows]) for i in range(5)
    ]
    print(
        f"  {headers[0]:<{widths[0]}}  {headers[1]:<{widths[1]}}  "
        f"{headers[2]:<{widths[2]}}  {headers[3]:<{widths[3]}}  {headers[4]}"
    )
    for m_id, caps, status, cache_label, size_str in raw_rows:
        status_pad = " " * (widths[2] - len(status))
        cache_styled = (
            c("36", cache_label) if cache_label == "cached" else c("2", cache_label)
        )
        cache_pad = " " * (widths[3] - len(cache_label))
        print(
            f"  {m_id:<{widths[0]}}  {c('35', caps)}{' ' * (widths[1] - len(caps))}  "
            f"{style_status(status)}{status_pad}  {cache_styled}{cache_pad}  {size_str}"
        )


def read_key(fd: int) -> str:
    ch = os.read(fd, 1)
    if ch == b"\x1b":
        if select.select([fd], [], [], 0.05)[0]:
            ch2 = os.read(fd, 1)
            if ch2 == b"[" and select.select([fd], [], [], 0.05)[0]:
                ch3 = os.read(fd, 1)
                if ch3 == b"A":
                    return "UP"
                if ch3 == b"B":
                    return "DOWN"
        return "ESC"
    if ch in (b"\r", b"\n"):
        return "ENTER"
    if ch in (b"\x03", b"\x04"):
        return "CANCEL"
    return ch.decode("utf-8", errors="ignore")


def select_model(
    models: list[dict[str, object]],
    current: str | None = None,
    filter_display: bool = True,
) -> str | None:
    display = display_models(models) if filter_display else models
    if not display:
        print("No models available.")
        return None
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print(
            "Interactive model selector requires a TTY. Pass a model name directly.",
            file=sys.stderr,
        )
        return None

    idx = 0
    if current:
        for i, m in enumerate(display):
            if m["id"] == current:
                idx = i
                break

    name_width = max(len(str(m["id"])) for m in display)
    total_lines = len(display) + 1
    fd = sys.stdin.fileno()
    old_attrs = termios.tcgetattr(fd)
    drawn = False

    def _render(move_up: bool) -> None:
        nonlocal drawn
        if move_up:
            sys.stdout.write(f"\x1b[{total_lines}A")
        header = (
            "Select a model (↑/↓ or j/k, Enter to confirm, "
            "1-9 quick select, q/Esc to cancel):"
        )
        sys.stdout.write(f"\r\x1b[K{c('1', header)}\r\n")
        for i, m in enumerate(display):
            m_id = str(m["id"])
            caps_lbl = ",".join(str(x) for x in (m.get("capabilities") or ["chat"]))
            cache_lbl = "cached" if m["cached"] else "not downloaded"
            size_lbl = fmt_bytes(int(m["size_bytes"]))
            meta = f"[{m['status']}, {caps_lbl}, {cache_lbl}, {size_lbl}]"
            num = f"{i + 1}." if i < 9 else "  "
            if i == idx:
                line = f"  > {num} {m_id:<{name_width}}  {meta}"
                sys.stdout.write(f"\r\x1b[K{c('1;36', line)}\r\n")
            else:
                line = f"    {num} {m_id:<{name_width}}  {c('2', meta)}"
                sys.stdout.write(f"\r\x1b[K{line}\r\n")
        sys.stdout.flush()
        drawn = True

    try:
        tty.setraw(fd)
        sys.stdout.write("\x1b[?25l")
        _render(move_up=False)
        while True:
            key = read_key(fd)
            if key in ("UP", "k"):
                idx = (idx - 1) % len(display)
                _render(move_up=True)
            elif key in ("DOWN", "j"):
                idx = (idx + 1) % len(display)
                _render(move_up=True)
            elif key == "ENTER":
                return str(display[idx]["id"])
            elif key in ("ESC", "CANCEL", "q"):
                return None
            elif key.isdigit() and 1 <= int(key) <= min(9, len(display)):
                return str(display[int(key) - 1]["id"])
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
        if drawn:
            sys.stdout.write(f"\x1b[{total_lines}A")
            for _ in range(total_lines):
                sys.stdout.write("\r\x1b[K\n")
            sys.stdout.write(f"\x1b[{total_lines}A")
        sys.stdout.write("\x1b[?25h")
        sys.stdout.flush()
