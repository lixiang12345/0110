#!/usr/bin/env python3
"""把终端输出（含 ANSI 颜色）渲染成 PNG。

用途：生成交付所需的"运行结果截图"。

为什么不直接截屏：截屏会把屏幕上其它窗口一起拍进去。这里的做法是先用 pty
真实运行命令、把带颜色的 stdout 存成 .ansi 文件（docs/run-logs/），
再由本脚本渲染成图片——图片内容与终端里跑出来的一字不差，且不含任何屏幕内容。

中文对齐：终端里汉字占两列，而 Menlo 这类等宽字体的 CJK 回退字形宽度并非
西文字符的两倍，直接放进 <pre> 会错行。这里给每个宽字符套一个
width:2ch 的 inline-block，与 report.py 里 _width() 的假设保持一致。

用法：
    python3 tools/render_terminal.py docs/run-logs/evaluate.ansi out.png "标题"
"""

from __future__ import annotations

import html
import re
import subprocess
import sys
import tempfile
from pathlib import Path

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# ANSI SGR -> CSS class
SGR_CLASS = {
    "1": "b",
    "2": "dim",
    "31": "red",
    "32": "green",
    "33": "yellow",
    "36": "cyan",
}

CSS = """
:root { color-scheme: dark; }
* { margin: 0; padding: 0; box-sizing: border-box; }
body {
  background: #11141a;
  padding: 22px 26px 26px;
  font-family: Menlo, "SF Mono", monospace;
  font-size: 13.5px;
  line-height: 1.55;
}
.chrome { display: flex; align-items: center; gap: 7px; margin-bottom: 16px; }
.dot { width: 11px; height: 11px; border-radius: 50%; }
.dot.r { background: #ff5f57; } .dot.y { background: #febc2e; } .dot.g { background: #28c840; }
.title {
  margin-left: 10px; color: #7d8797; font-size: 12px;
  font-family: -apple-system, "PingFang SC", sans-serif; letter-spacing: .02em;
}
pre { color: #c9d1d9; white-space: pre; }
.w { display: inline-block; width: 2ch; text-align: left; }
.b { font-weight: 700; color: #f0f6fc; }
.dim { color: #6e7681; }
.red { color: #ff7b72; }
.green { color: #3fb950; }
.yellow { color: #d29922; }
.cyan { color: #56d4dd; }
.prompt { color: #3fb950; font-weight: 700; }
.cmd { color: #f0f6fc; }
"""

_ANSI = re.compile(r"\x1b\[([0-9;]*)m")
_CLEAN = re.compile(r"\x1b\][^\x07]*\x07|\x1b\[[0-9;?]*[A-Za-z]|[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# BSD script(1) 会在记录开头写一行字面量 "^D" 加退格符
_SCRIPT_EOF = re.compile(r"^\^D[\x00-\x08\x0b-\x1f]*\n", re.MULTILINE)


def _is_wide(ch: str) -> bool:
    """与 report.py 的 _width() 保持一致的宽字符判定。

    注意 ─（U+2500）不在此列：它属于 East Asian Ambiguous，终端里占一列，
    误判成两列会让分隔线比表格宽出一截。
    """
    return "一" <= ch <= "鿿" or ch in "（）：、，。"


def _wrap(text: str) -> str:
    """转义并给宽字符套固定宽度盒子。"""
    out: list[str] = []
    for ch in text:
        esc = html.escape(ch)
        out.append(f'<span class="w">{esc}</span>' if _is_wide(ch) else esc)
    return "".join(out)


def ansi_to_html(raw: str) -> str:
    """把 SGR 序列翻译成嵌套 span，其余控制字符丢掉。"""
    raw = raw.replace("\r\n", "\n").replace("\r", "")
    raw = _SCRIPT_EOF.sub("", raw).strip("\n")
    parts: list[str] = []
    open_spans = 0
    pos = 0

    for m in _ANSI.finditer(raw):
        parts.append(_wrap(_CLEAN.sub("", raw[pos : m.start()])))
        codes = [c for c in m.group(1).split(";") if c]
        if not codes or "0" in codes:
            parts.append("</span>" * open_spans)
            open_spans = 0
        else:
            for code in codes:
                cls = SGR_CLASS.get(code)
                if cls:
                    parts.append(f'<span class="{cls}">')
                    open_spans += 1
        pos = m.end()

    parts.append(_wrap(_CLEAN.sub("", raw[pos:])))
    parts.append("</span>" * open_spans)
    return "".join(parts)


def build_html(ansi_path: Path, title: str, command: str) -> tuple[str, int, int]:
    raw = ansi_path.read_text(encoding="utf-8", errors="replace")
    body = ansi_to_html(raw)

    cleaned = _SCRIPT_EOF.sub("", raw.replace("\r", "")).strip("\n")
    lines = cleaned.split("\n")
    plain = [_CLEAN.sub("", _ANSI.sub("", ln)) for ln in lines]
    cols = max((sum(2 if _is_wide(c) else 1 for c in ln) for ln in plain), default=80)

    width = int(cols * 8.13) + 60
    height = int((len(plain) + 3) * 20.9) + 60

    doc = f"""<!doctype html><meta charset="utf-8"><style>{CSS}</style>
<div class="chrome">
  <span class="dot r"></span><span class="dot y"></span><span class="dot g"></span>
  <span class="title">{html.escape(title)}</span>
</div>
<pre><span class="prompt">$</span> <span class="cmd">{html.escape(command)}</span>
{body}</pre>"""
    return doc, max(width, 640), height


def render(ansi_path: Path, out_png: Path, title: str, command: str) -> None:
    doc, width, height = build_html(ansi_path, title, command)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    if out_png.exists():
        out_png.unlink()

    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "page.html"
        page.write_text(doc, encoding="utf-8")
        cmd = [
            CHROME,
            "--headless",
            "--disable-gpu",
            "--hide-scrollbars",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--virtual-time-budget=3000",
            "--force-device-scale-factor=2",
            f"--window-size={width},{height}",
            f"--screenshot={out_png}",
            f"--user-data-dir={tmp}/profile",
            page.as_uri(),
        ]
        # Chrome 偶尔截完图不退出，图片已经落地就不必等它
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=45)
        except subprocess.TimeoutExpired:
            if not out_png.exists():
                raise

    if not out_png.exists():
        raise RuntimeError(f"渲染失败，未生成 {out_png}")
    print(f"{out_png}  ({width}x{height} @2x)")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print(__doc__)
        raise SystemExit(2)
    src, dst, ttl = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    cmd = sys.argv[4] if len(sys.argv) > 4 else ttl
    render(src, dst, ttl, cmd)
