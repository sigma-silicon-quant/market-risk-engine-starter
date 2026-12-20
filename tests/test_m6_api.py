"""M6: API endpoints on the synthetic fixture (no network)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from mre.api.app import app

pytestmark = pytest.mark.m6


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as c:
        yield c  # type: ignore[misc]


@pytest.mark.provided
def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["n_positions"] == 8
    assert body["data_source"] in {"synthetic", "market"}


@pytest.mark.parametrize("method", ["hs", "parametric", "parametric_ewma", "mc_normal", "mc_t"])
def test_var_methods(client: TestClient, method: str) -> None:
    r = client.get("/var", params={"method": method, "confidence": 0.99, "horizon": 1})
    assert r.status_code == 200
    b = r.json()
    assert b["measure"] == "VaR" and b["value"] > 0 and b["currency"] == "USD"


def test_es_at_least_var_same_confidence(client: TestClient) -> None:
    v = client.get("/var", params={"method": "hs", "confidence": 0.975}).json()["value"]
    e = client.get("/es", params={"method": "hs", "confidence": 0.975}).json()["value"]
    assert e >= v


def test_var_matches_engine(client: TestClient) -> None:
    from mre.api.app import engine

    r = client.get("/var", params={"method": "hs"}).json()
    assert r["value"] == pytest.approx(engine().hs().var)


def test_bad_parameters_rejected(client: TestClient) -> None:
    assert client.get("/var", params={"method": "magic"}).status_code == 422
    assert client.get("/var", params={"confidence": 1.5}).status_code == 422
    assert client.get("/var", params={"horizon": 0}).status_code == 422


def test_attribution_sums(client: TestClient) -> None:
    b = client.get("/attribution").json()
    total = sum(p["component_var"] for p in b["positions"])
    assert total == pytest.approx(b["total_parametric_var"], rel=1e-10)


def test_backtest(client: TestClient) -> None:
    b = client.get("/backtest", params={"days": 60}).json()
    assert b["days"] == 60 and b["zone"] in {"green", "yellow", "red"}
    assert len(b["exception_dates"]) == b["exceptions"]


def test_post_portfolio(client: TestClient) -> None:
    payload = {
        "portfolio": {
            "name": "two stocks",
            "positions": [
                {"id": "a", "type": "equity", "ticker": "AAPL", "notional": 1_000_000},
                {"id": "b", "type": "equity", "ticker": "MSFT", "notional": -500_000},
            ],
        },
        "methods": ["hs", "parametric"],
    }
    r = client.post("/portfolio", json=payload)
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["total_value"] == pytest.approx(500_000)
    assert {x["method"] for x in b["results"]} == {"hs", "parametric"}


def test_post_portfolio_validation(client: TestClient) -> None:
    bad = {
        "portfolio": {"positions": [{"id": "x", "type": "equity", "ticker": "NOPE", "notional": 1}]}
    }
    assert client.post("/portfolio", json=bad).status_code == 422
    dup = {
        "portfolio": {
            "positions": [
                {"id": "x", "type": "equity", "ticker": "AAPL", "notional": 1},
                {"id": "x", "type": "equity", "ticker": "MSFT", "notional": 1},
            ]
        }
    }
    assert client.post("/portfolio", json=dup).status_code == 422
    assert client.post("/portfolio", json={"portfolio": {"positions": []}}).status_code == 422


def test_openapi_docs(client: TestClient) -> None:
    assert client.get("/docs").status_code == 200
    spec = client.get("/openapi.json").json()
    assert {"/health", "/var", "/es", "/attribution", "/backtest", "/portfolio"} <= set(
        spec["paths"]
    )
