"""Generate a self-contained HTML page from the layout tree.

One file, no external assets: the CSS is inline, the only picture is an inline
SVG icon, and every element carries `data-el` and `data-kind` so the page can be
inspected (and measured) afterwards.
"""

from __future__ import annotations

import html
from typing import Dict, List, Optional

from .classify import Element
from .config import Config
from .layout import LayoutNode

PLACEHOLDER_ICON = (
    '<svg viewBox="0 0 48 48" width="34%" height="34%" aria-hidden="true">'
    '<rect x="3" y="7" width="42" height="34" rx="5" fill="none" stroke="currentColor" stroke-width="2.4"/>'
    '<circle cx="33" cy="18" r="4" fill="currentColor" opacity=".85"/>'
    '<path d="M7 36l11-13 8 9 6-6 9 10z" fill="currentColor" opacity=".55"/></svg>'
)


def render_page(elements: List[Element], layout: LayoutNode, page_w: float, page_h: float,
                texts: Dict[int, str], language: str, direction: str, cfg: Config) -> str:
    by_id = {e.id: e for e in elements}
    scale = cfg.render.design_width / max(page_w, 1.0)
    ctx = _Ctx(by_id, texts, scale, cfg, language, direction)

    body = "".join(
        _render_node(child, layout.places.get(child.id), ctx)
        for child in layout.children
    )
    page_style = _grid_style(layout)
    title_text = next((texts.get(e.id) for e in elements if e.kind == "title" and texts.get(e.id)),
                      "Sketch page")
    title_text = (title_text or "Sketch page")[:80]

    return f"""<!doctype html>
<html lang="{html.escape(language)}" dir="{html.escape(direction)}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title_text)}</title>
<style>
{CSS}
</style>
</head>
<body>
<main class="page grid" data-el="root" style="{page_style};--accent:{cfg.render.accent};--accent2:{cfg.render.accent_2};--ink:{cfg.render.ink};--muted:{cfg.render.muted};--line:{cfg.render.border};--radius:{cfg.render.radius}px">
{body}
</main>
</body>
</html>
"""


class _Ctx:
    def __init__(self, by_id: Dict[int, Element], texts: Dict[int, str], scale: float,
                 cfg: Config, language: str, direction: str) -> None:
        self.by_id = by_id
        self.texts = texts
        self.scale = scale
        self.cfg = cfg
        self.language = language
        self.direction = direction


def _grid_style(node: LayoutNode) -> str:
    if not node.columns or not node.rows:
        return "display:block"
    cols = " ".join(f"{max(c, 0.005) * 1000:.2f}fr" for c in node.columns)
    rows = " ".join(f"{max(r, 8.0):.1f}px" for r in node.rows)
    return f"grid-template-columns:{cols};grid-template-rows:{rows}"


def _font(px: float, lo: float = 11.0, hi: float = 76.0) -> str:
    return f"{max(lo, min(hi, px)):.1f}px"


def _fit(px: float, text: str, box_w: float, lo: float = 11.0) -> float:
    """Keep one-line text inside the box it was drawn in."""
    if text and box_w > 0:
        px = min(px, box_w / max(4.0, len(text)) / 0.60)
    return max(lo, px)


def _render_node(node: LayoutNode, place, ctx: _Ctx) -> str:
    element = ctx.by_id.get(node.id)
    if element is None:
        return ""
    pos = ""
    if place:
        c0, c1, r0, r1 = place
        pos = f"grid-column:{c0 + 1} / {c1 + 1};grid-row:{r0 + 1} / {r1 + 1};"
    if node.children:
        pos += _grid_style(node) + ";"
    attrs = f'data-el="{element.id}" data-kind="{html.escape(element.kind)}"'
    text = ctx.texts.get(element.id, "")
    size = element.font_px * ctx.scale
    kind = element.kind

    if kind == "card":
        inner = "".join(_render_node(child, node.places.get(child.id), ctx) for child in node.children)
        return f'<section class="card grid" {attrs} style="{pos}">{inner}</section>'
    if kind == "title":
        return f'<h1 {attrs} style="{pos}font-size:{_font(size * 1.02)}">{html.escape(text)}</h1>'
    if kind == "heading":
        return f'<h2 {attrs} style="{pos}font-size:{_font(size)}">{html.escape(text)}</h2>'
    if kind == "subtitle":
        return f'<p class="sub" {attrs} style="{pos}font-size:{_font(size)}">{html.escape(text)}</p>'
    if kind == "text":
        return f'<p class="body" {attrs} style="{pos}font-size:{_font(size)}">{html.escape(text)}</p>'
    if kind == "nav":
        items = [t for t in (text.split("|") if text else []) if t.strip()]
        links = "".join(f"<a href=\"#\">{html.escape(t.strip())}</a>" for t in items)
        return f'<nav {attrs} style="{pos}font-size:{_font(size * 0.95, 12, 22)}">{links}</nav>'
    if kind == "logo":
        return f'<div class="logo" {attrs} style="{pos}font-size:{_font(size * 1.1, 13, 30)}">{html.escape(text)}</div>'
    if kind == "button":
        return f'<button type="button" {attrs} style="{pos}font-size:{_font(size * 0.95, 12, 20)}">{html.escape(text)}</button>'
    if kind == "input":
        return (f'<input {attrs} style="{pos}font-size:{_font(size * 0.9, 12, 18)}" '
                f'placeholder="{html.escape(text)}" aria-label="{html.escape(text)}">')
    if kind == "image":
        label = f'<span class="ph-label">{html.escape(text)}</span>' if text else ""
        return f'<div class="ph" {attrs} style="{pos}">{PLACEHOLDER_ICON}{label}</div>'
    if kind == "divider":
        return f'<hr {attrs} style="{pos}">'
    if kind == "footer":
        return f'<footer {attrs} style="{pos}font-size:{_font(size, 11, 18)}">{html.escape(text)}</footer>'
    return f'<div class="body" {attrs} style="{pos}font-size:{_font(size)}">{html.escape(text)}</div>'


CSS = """
*,*::before,*::after{box-sizing:border-box}
html,body{margin:0;padding:0}
body{
  background:#eef2f7;
  color:var(--ink);
  font-family:'Segoe UI','Noto Kufi Arabic','Noto Naskh Arabic',Tahoma,system-ui,-apple-system,'Helvetica Neue',Arial,sans-serif;
  -webkit-font-smoothing:antialiased;
  text-rendering:optimizeLegibility;
}
.page{
  width:100%;max-width:1200px;margin:0 auto;background:var(--surface,#fff);
  overflow:hidden;position:relative;
}
.grid{display:grid;align-items:stretch;justify-items:stretch;gap:0;direction:ltr}
h1,h2,p,figure{margin:0;overflow:hidden}
h1,h2,.sub,.logo,footer{display:flex;align-items:center;align-self:stretch;overflow:hidden}
h1{font-weight:800;line-height:1.15;letter-spacing:-.02em}
h2{font-weight:700;line-height:1.15;letter-spacing:-.01em}
.sub{color:var(--muted);line-height:1.15}
.body{color:#334155;line-height:1.15;overflow:hidden}
nav{display:flex;align-items:center;gap:.35em;justify-content:space-between;
    font-weight:600;color:#334155;overflow:hidden;white-space:nowrap}
nav a{color:inherit;text-decoration:none;padding:.35em .55em;border-radius:8px;transition:background .15s}
nav a:hover{background:#f1f5f9}
.logo{font-weight:800;letter-spacing:-.01em;color:var(--ink)}
button{
  border:0;border-radius:10px;background:var(--accent);color:#fff;font-weight:700;
  font-family:inherit;cursor:pointer;width:100%;height:100%;padding:0 1em;
  box-shadow:0 6px 16px -8px var(--accent);transition:transform .12s ease,box-shadow .12s ease;
}
button:hover{transform:translateY(-1px);box-shadow:0 10px 22px -10px var(--accent)}
input{
  width:100%;height:100%;border:1px solid #cbd5e1;border-radius:10px;padding:0 .9em;
  font-family:inherit;color:var(--ink);background:#fff;outline:none;
}
input:focus{border-color:var(--accent);box-shadow:0 0 0 3px color-mix(in srgb,var(--accent) 18%,transparent)}
.card{border:1px solid #e6ebf2;border-radius:16px;background:#fff;
      box-shadow:0 1px 2px rgba(15,23,42,.05);overflow:hidden}
.ph{
  background:linear-gradient(135deg,#eef2ff 0%,#e0e7ff 55%,#ede9fe 100%);
  border-radius:12px;display:flex;flex-direction:column;align-items:center;justify-content:center;
  gap:.4em;color:#6366f1;overflow:hidden;
}
.ph-label{font-size:12px;font-weight:600;color:#4f46e5;opacity:.85}
hr{border:0;border-top:1px solid var(--line);margin:0;align-self:center}
footer{color:#64748b}
"""


def texts_for(elements: List[Element], labels: Optional[Dict[int, str]], language: str,
              scale: float, cfg: Config) -> Dict[int, str]:
    from . import content

    out: Dict[int, str] = {}
    for element in elements:
        if element.absorbed:
            continue
        if labels and element.id in labels and str(labels[element.id]).strip():
            out[element.id] = str(labels[element.id]).strip()
            continue
        if element.kind in ("divider", "card"):
            continue
        out[element.id] = content.placeholder(element, language, scale, cfg)
    return out
