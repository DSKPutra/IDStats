"""Generator soal cerita: setiap soal acak harus bisa diterjemahkan kembali dan diselesaikan solver."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import EXAMPLES_DIR
from app.core.errors import SolverError
from app.main import app
from app.services.story_gen import GENERATORS, generate
from app.services.story_rules import interpret

PAGES = json.loads((Path(__file__).parent / "story_pages.json").read_text(encoding="utf-8"))
client = TestClient(app)


def _page(vid: str) -> dict:
    return next(p for p in PAGES.values() if any(v["id"] == vid for v in p["variants"]))


@pytest.mark.parametrize("vid", sorted(GENERATORS))
def test_soal_acak_bisa_diterjemahkan_dan_diselesaikan(vid):
    page = _page(vid)
    ids = [v["id"] for v in page["variants"]]
    endpoint = json.loads((EXAMPLES_DIR / page["module"] / f"{vid}.json").read_text())["endpoint"]
    for seed in range(12):
        g = generate(ids, vid, seed)
        assert g["variant_id"] == vid
        out = interpret(g["text"], page["title"], page["module"], page["variants"])
        assert out["variant_id"] == vid and out["complete"], (seed, g["text"], out)
        res = client.post(f"/api{endpoint}", json=out["input"])
        assert res.status_code == 200, (seed, g["text"], res.text)


def test_deterministik_dan_varian_acak():
    assert generate(["simplex"], "simplex", 7) == generate(["simplex"], "simplex", 7)
    g = generate(["simplex", "big-m", "two-phase"], None, 3)
    assert g["variant_id"] in ("simplex", "big-m", "two-phase")
    with pytest.raises(SolverError):
        generate(["goal-programming"])


def test_endpoint_generate():
    res = client.post("/api/story/generate", json={"variants": ["mms", "mmsk"], "variant_id": "mmsk"})
    assert res.status_code == 200
    body = res.json()
    assert body["variant_id"] == "mms" and len(body["text"]) > 50 and isinstance(body["seed"], int)
    assert client.post("/api/story/generate", json={"variants": ["matrix"]}).status_code == 422
