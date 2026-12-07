"""The BeyondRAG fact sheets: every episode on one page, its numbers, what it built, what it measured, the
lessons learned and the limits. Reads only the README and the files in web/: no database, no search engine.

    python -m web      # http://localhost:8094
"""
from __future__ import annotations

import re
from pathlib import Path

import markdown
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from web.episodes import BY_N, EPISODES, SERIES_LESSONS, readme_section

STATIC = Path(__file__).resolve().parent / "static"
REPO = "https://github.com/metemertkan/BeyondRAG/tree/main/"

app = FastAPI(title="BeyondRAG")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def _episode(n: int) -> dict:
    ep = BY_N.get(n)
    if ep is None:
        raise HTTPException(404, "no such episode")
    return ep


def _html(text: str) -> str:
    """Markdown to HTML. In-page README anchors point at the episode pages; other relative links go to GitHub."""
    html = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])

    def link(m: re.Match) -> str:
        href = m.group(1)
        ep = re.match(r"#episode-(\d+)-", href)
        if ep:
            return f'href="#/ep/{ep.group(1)}"'
        if href.startswith("http"):
            return f'href="{href}" target="_blank" rel="noopener"'
        if href.startswith(("#", "mailto:")):
            return m.group(0)
        return f'href="{REPO}{href.lstrip("./")}" target="_blank" rel="noopener"'

    html = re.sub(r'href="([^"]*)"', link, html)
    return html.replace("<table>", '<div class="table-wrap"><table>').replace("</table>", "</table></div>")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/episodes")
def episodes():
    return {"lessons": SERIES_LESSONS, "episodes": [
        {k: ep[k] for k in ("n", "title", "question", "scale", "answer", "facts")} for ep in EPISODES]}


@app.get("/api/episodes/{n}")
def episode(n: int):
    ep = _episode(n)
    return {**ep, "code_links": [REPO + c for c in ep["code"]]}


@app.get("/api/episodes/{n}/writeup")
def writeup(n: int):
    _episode(n)
    return {"html": _html(readme_section(n))}
