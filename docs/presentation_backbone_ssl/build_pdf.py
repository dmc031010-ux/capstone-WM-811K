"""Convert REPORT.md + embedded PNG figures into a crisp, print-styled Korean PDF via Edge headless."""
from __future__ import annotations

import base64
import html
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MD_PATH = os.path.join(HERE, "REPORT.md")
HTML_PATH = os.path.join(HERE, "REPORT.html")
PDF_PATH = os.path.join(HERE, "REPORT.pdf")
EDGE_EXE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def _embed_img(rel_path: str) -> str:
    abs_path = os.path.normpath(os.path.join(HERE, rel_path))
    if not os.path.exists(abs_path):
        return rel_path
    with open(abs_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _inline(text: str) -> str:
    # Escape HTML first (except we'll handle markdown tokens cleanly)
    # Protect inline code spans
    codes = []
    def _save_code(m):
        codes.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00CODE{len(codes)-1}\x00"
    text = re.sub(r"`([^`]+)`", _save_code, text)

    # Protect images ![alt](src)
    imgs = []
    def _save_img(m):
        alt = html.escape(m.group(1))
        src = _embed_img(m.group(2))
        imgs.append(
            f'<figure class="fig"><img src="{src}" alt="{alt}">'
            f'<figcaption>{alt}</figcaption></figure>'
        )
        return f"\x00IMG{len(imgs)-1}\x00"
    text = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", _save_img, text)

    # Protect links [label](url)
    links = []
    def _save_link(m):
        label = _inline_simple(m.group(1))
        url = html.escape(m.group(2))
        links.append(f'<a href="{url}">{label}</a>')
        return f"\x00LINK{len(links)-1}\x00"
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _save_link, text)

    text = _inline_simple(text)

    for i, v in enumerate(links):
        text = text.replace(f"\x00LINK{i}\x00", v)
    for i, v in enumerate(imgs):
        text = text.replace(f"\x00IMG{i}\x00", v)
    for i, v in enumerate(codes):
        text = text.replace(f"\x00CODE{i}\x00", v)
    return text


def _inline_simple(s: str) -> str:
    s = html.escape(s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*([^*\n]+)\*", r"<em>\1</em>", s)
    return s


def _split_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def _parse_align(sep_line: str) -> list[str]:
    cells = _split_row(sep_line)
    aligns = []
    for c in cells:
        c = c.strip()
        if c.startswith(":") and c.endswith(":"):
            aligns.append("center")
        elif c.endswith(":"):
            aligns.append("right")
        else:
            aligns.append("left")
    return aligns


def md_to_html(md_text: str) -> str:
    lines = md_text.replace("\r\n", "\n").split("\n")
    out = []
    i = 0
    n = len(lines)
    list_stack: list[tuple[int, str]] = []  # (indent, 'ul'|'ol')

    def close_lists(target_indent: int = -1):
        while list_stack and list_stack[-1][0] > target_indent:
            _, tag = list_stack.pop()
            out.append(f"</{tag}>")

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Blank line
        if not stripped:
            close_lists(-1)
            i += 1
            continue

        # Horizontal rule
        if re.match(r"^-{3,}$", stripped):
            close_lists(-1)
            out.append("<hr>")
            i += 1
            continue

        # Headings
        hm = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if hm:
            close_lists(-1)
            lvl = len(hm.group(1))
            content = _inline(hm.group(2).strip())
            cls = ""
            if lvl == 2 and any(content.startswith(p) for p in ("1.", "2.", "3.", "4.", "5.")):
                cls = ' class="section-break"'
            out.append(f"<h{lvl}{cls}>{content}</h{lvl}>")
            i += 1
            continue

        # Blockquote
        if stripped.startswith(">"):
            close_lists(-1)
            bq_lines = []
            while i < n and lines[i].strip().startswith(">"):
                bq_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            inner_html = md_to_html("\n".join(bq_lines))
            out.append(f'<div class="callout">{inner_html}</div>')
            continue

        # Table
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            close_lists(-1)
            header = _split_row(lines[i])
            aligns = _parse_align(lines[i + 1])
            i += 2
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(_split_row(lines[i]))
                i += 1
            th_html = "".join(
                f'<th style="text-align:{aligns[j] if j < len(aligns) else "left"}">{_inline(c)}</th>'
                for j, c in enumerate(header)
            )
            tr_html = []
            for r in rows:
                tds = "".join(
                    f'<td style="text-align:{aligns[j] if j < len(aligns) else "left"}">{_inline(c)}</td>'
                    for j, c in enumerate(r)
                )
                tr_html.append(f"<tr>{tds}</tr>")
            ncols = len(header)
            tcls = "wide-table" if ncols >= 8 else ""
            out.append(
                f'<div class="table-wrap"><table class="{tcls}"><thead><tr>{th_html}</tr></thead>'
                f'<tbody>{"".join(tr_html)}</tbody></table></div>'
            )
            continue

        # Standalone image line
        if re.match(r"^!\[[^\]]*\]\([^)]+\)$", stripped):
            close_lists(-1)
            out.append(_inline(stripped))
            i += 1
            continue

        # Unordered / Ordered list item
        lm_u = re.match(r"^(\s*)[-*]\s+(.*)$", line)
        lm_o = re.match(r"^(\s*)\d+\.\s+(.*)$", line)
        if lm_u or lm_o:
            m = lm_u or lm_o
            indent = len(m.group(1))
            tag = "ul" if lm_u else "ol"
            item_html = _inline(m.group(2).strip())

            while list_stack and list_stack[-1][0] > indent:
                _, old_tag = list_stack.pop()
                out.append(f"</{old_tag}>")
            if not list_stack or list_stack[-1][0] < indent:
                list_stack.append((indent, tag))
                out.append(f"<{tag}>")
            elif list_stack[-1][1] != tag:
                _, old_tag = list_stack.pop()
                out.append(f"</{old_tag}>")
                list_stack.append((indent, tag))
                out.append(f"<{tag}>")
            out.append(f"<li>{item_html}</li>")
            i += 1
            continue

        # Paragraph
        close_lists(-1)
        p_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (not nxt or nxt.startswith("#") or nxt.startswith(">") or nxt.startswith("|")
                    or re.match(r"^-{3,}$", nxt) or re.match(r"^[-*]\s+", lines[i].lstrip())
                    or re.match(r"^\d+\.\s+", lines[i].lstrip())
                    or re.match(r"^!\[", nxt)):
                break
            p_lines.append(nxt)
            i += 1
        out.append(f'<p>{"<br>".join(_inline(pl) for pl in p_lines)}</p>')

    close_lists(-1)
    return "\n".join(out)


CSS = """
@page {
    size: A4 portrait;
    margin: 11mm 11mm 12mm 11mm;
    @bottom-center {
        content: counter(page) " / " counter(pages);
        font-family: "Malgun Gothic", sans-serif;
        font-size: 7.5pt;
        color: #64748B;
    }
}
* { box-sizing: border-box; }
body {
    font-family: "Malgun Gothic", "Noto Sans KR", sans-serif;
    font-size: 8.2pt;
    line-height: 1.46;
    color: #1E293B;
    margin: 0;
    padding: 0;
    word-break: keep-all;
}
h1 {
    font-size: 18pt;
    color: #264653;
    border-bottom: 3px solid #E76F51;
    padding-bottom: 6px;
    margin: 0 0 4px 0;
    line-height: 1.3;
}
h2 {
    font-size: 12.6pt;
    color: #264653;
    border-left: 5px solid #2A9D8F;
    padding: 3px 0 3px 9px;
    margin: 18px 0 8px 0;
    background: #F4F9F8;
    border-radius: 0 4px 4px 0;
    break-after: avoid;
    page-break-after: avoid;
}
h2.section-break {
    page-break-before: always;
    break-before: page;
    margin-top: 2px;
}
h3 {
    font-size: 10.2pt;
    color: #0072B2;
    margin: 13px 0 5px 0;
    border-bottom: 1px solid #E2E8F0;
    padding-bottom: 2px;
    break-after: avoid;
    page-break-after: avoid;
}
h4 {
    font-size: 9.2pt;
    color: #334155;
    margin: 10px 0 4px 0;
    break-after: avoid;
    page-break-after: avoid;
}
p {
    margin: 4px 0 7px 0;
}
ul, ol {
    margin: 3px 0 7px 0;
    padding-left: 18px;
}
li {
    margin-bottom: 2.5px;
}
hr {
    border: none;
    border-top: 1px solid #CBD5E1;
    margin: 11px 0;
}
code {
    font-family: Consolas, "Courier New", monospace;
    font-size: 7.7pt;
    background: #F1F5F9;
    color: #0F172A;
    padding: 0.8px 3.5px;
    border-radius: 3px;
    border: 0.5px solid #E2E8F0;
}
strong { color: #0F172A; }
a { color: #0072B2; text-decoration: none; }
.callout {
    background: #F8FAFC;
    border-left: 4px solid #E76F51;
    border-top: 0.6px solid #E2E8F0;
    border-right: 0.6px solid #E2E8F0;
    border-bottom: 0.6px solid #E2E8F0;
    border-radius: 0 5px 5px 0;
    padding: 7px 11px;
    margin: 8px 0 10px 0;
    font-size: 8.1pt;
    color: #334155;
    break-inside: avoid;
    page-break-inside: avoid;
}
.callout p { margin: 2px 0; }
.callout ul, .callout ol { margin: 2px 0; padding-left: 16px; }
.fig {
    margin: 6px 0 8px 0;
    padding: 5px;
    background: #FFFFFF;
    border: 0.8px solid #E2E8F0;
    border-radius: 5px;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
}
.fig img {
    max-width: 100%;
    max-height: 94mm;
    width: auto;
    height: auto;
    display: block;
    margin: 0 auto;
}
.fig figcaption {
    font-size: 7.4pt;
    color: #64748B;
    margin-top: 4px;
    font-weight: bold;
}
.table-wrap {
    margin: 7px 0 10px 0;
    break-inside: avoid;
    page-break-inside: avoid;
}
table {
    width: 100%;
    border-collapse: collapse;
    font-size: 7.25pt;
    line-height: 1.36;
}
table.wide-table {
    font-size: 6.75pt;
}
thead { display: table-header-group; }
th {
    background: #264653;
    color: #FFFFFF;
    font-weight: bold;
    padding: 3.8px 4.5px;
    border: 0.6px solid #264653;
    vertical-align: middle;
}
th code {
    background: rgba(255, 255, 255, 0.18);
    color: #FFFFFF;
    border: 0.5px solid rgba(255, 255, 255, 0.35);
    font-size: 6.7pt;
    padding: 0.4px 2.5px;
}
td {
    padding: 3.0px 4.5px;
    border: 0.5px solid #CBD5E1;
    vertical-align: top;
}
tbody tr:nth-child(even) { background: #F8FAFC; }
tbody tr td code {
    font-size: 6.7pt;
    padding: 0.4px 2.5px;
    background: #EEF2F6;
}
"""


def main():
    with open(MD_PATH, encoding="utf-8") as f:
        md_text = f.read()

    # Keep the subtitle (first h2 right under h1) from triggering a page break
    body = md_to_html(md_text)
    full_html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>WM-811K 웨이퍼 결함 분류 성과 발표 보고서</title>
<style>{CSS}</style>
</head>
<body>
{body}
</body>
</html>
"""
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(full_html)
    print(f"Wrote HTML: {HTML_PATH} ({os.path.getsize(HTML_PATH):,} bytes)")

    html_url = "file:///" + HTML_PATH.replace("\\", "/")
    cmd = [
        EDGE_EXE,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        html_url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0 or not os.path.exists(PDF_PATH):
        print("STDERR:", res.stderr)
        sys.exit(1)
    print(f"Wrote PDF:  {PDF_PATH} ({os.path.getsize(PDF_PATH):,} bytes)")


if __name__ == "__main__":
    main()
