"""The fact-sheet site (web/): every episode renders, links are rewritten, nothing needs the RAG stack."""
from fastapi.testclient import TestClient

from web.app import _html, app
from web.episodes import EPISODES, SERIES_LESSONS

client = TestClient(app)


def test_every_episode_has_a_complete_fact_sheet_and_writeup():
    listing = client.get("/api/episodes").json()
    assert [e["n"] for e in listing["episodes"]] == list(range(1, 10))
    assert {l["n"] for l in SERIES_LESSONS} == {e["n"] for e in EPISODES}
    for ep in EPISODES:
        n = ep["n"]
        data = client.get(f"/api/episodes/{n}").json()
        assert len(data["facts"]) == 4 and data["built"] and data["measured"] and data["lessons"] and data["limits"]
        assert all(link.startswith("https://github.com/metemertkan/BeyondRAG/tree/main/") for link in data["code_links"])
        html = client.get(f"/api/episodes/{n}/writeup").json()["html"]
        assert len(html) > 1000, n
        for img in ep["images"]:
            assert client.get(f"/static/img/{img['file']}").status_code == 200


def test_links_go_to_episode_pages_or_github():
    html = _html("[ep4](#episode-4--trustworthy-answers) [code](./src/rag/trust.py) [web](https://example.com)")
    assert 'href="#/ep/4"' in html
    assert 'href="https://github.com/metemertkan/BeyondRAG/tree/main/src/rag/trust.py"' in html
    assert 'target="_blank"' in html


def test_unknown_episode_is_404():
    assert client.get("/api/episodes/10").status_code == 404
    assert client.get("/api/episodes/10/writeup").status_code == 404
