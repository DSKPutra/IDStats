"""Big-M & Dua Fase (Hillier Bab 4.6): hasil sama, langkah penjelas lengkap, deteksi tidak layak."""

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
MARY = "min Z = 0.4x1 + 0.5x2\n0.3x1 + 0.1x2 <= 2.7\n0.5x1 + 0.5x2 = 6\n0.6x1 + 0.4x2 >= 6"
WYNDOR_EQ = "max Z = 3x1 + 5x2\nx1 <= 4\n2x2 <= 12\n3x1 + 2x2 = 18"
INFEASIBLE = "max Z = 3x1 + 2x2\nx1 + x2 <= 2\n2x1 + 2x2 >= 8"


def solve(model: str, method: str) -> dict:
    res = client.post("/api/lp/simplex", json={"model": model, "method": method})
    assert res.status_code == 200, res.text
    return res.json()


@pytest.mark.parametrize("method", ["bigm", "twophase"])
@pytest.mark.parametrize(
    ("model", "z", "x"), [(MARY, 5.25, {"x1": 7.5, "x2": 4.5}), (WYNDOR_EQ, 36, {"x1": 2, "x2": 6})]
)
def test_hasil_buku(method, model, z, x):
    r = solve(model, method)
    assert r["result"]["z"] == pytest.approx(z)
    for k, v in x.items():
        assert r["result"]["x"][k] == pytest.approx(v)


def test_langkah_big_m_menampilkan_fungsi_tujuan_berpenalti():
    steps = solve(MARY, "bigm")["steps"]
    obj = next(s for s in steps if s["title"] == "Fungsi tujuan Big-M")
    assert (
        r"\min\; Z" in obj["latex"]
        and r"+ M\left(a_{2} + a_{3}\right)" in obj["latex"]
        and r"\max\; (-Z)" in obj["latex"]
    )
    assert (
        r"- M\left(a_{3}\right)"
        in next(s for s in solve(WYNDOR_EQ, "bigm")["steps"] if s["title"] == "Fungsi tujuan Big-M")["latex"]
    )


def test_langkah_dua_fase():
    titles = [s["title"] for s in solve(MARY, "twophase")["steps"]]
    assert (
        titles.index("Fase 1: minimumkan jumlah variabel artifisial")
        < titles.index("Fase 1 selesai: W* = 0")
        < titles.index("Fase 2: kembalikan fungsi tujuan asli")
    )


@pytest.mark.parametrize(("method", "last"), [("bigm", "Tidak layak"), ("twophase", "Fase 1 selesai: tidak layak")])
def test_tidak_layak(method, last):
    r = solve(INFEASIBLE, method)
    assert r["result"]["status"] == "infeasible" and r["steps"][-1]["title"] == last
