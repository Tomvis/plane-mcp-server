"""Plane being down is not a credentials verdict: header auth answers 503, not 401 (HERMES-75)."""

import httpx
import pytest
from fastmcp import FastMCP
from starlette.testclient import TestClient

from plane_mcp.auth import PlaneHeaderAuthProvider
from plane_mcp.auth import plane_header_auth_provider as hap

INIT = {"jsonrpc": "2.0", "method": "initialize", "id": 1}
HEADERS = {"Authorization": "Bearer plane_api_x", "x-workspace-slug": "home"}


@pytest.fixture()
def plane(monkeypatch):
    """Route the provider's /users/me/ call to a scripted list of answers."""
    answers: list = []
    calls: list = []
    real_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        answer = answers.pop(0) if len(answers) > 1 else answers[0]
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(answer, json={})

    def client(**kw):
        return real_client(transport=httpx.MockTransport(handler), **kw)

    monkeypatch.setattr(hap.httpx, "AsyncClient", client)
    monkeypatch.setattr(hap, "VALIDATION_RETRY_DELAYS", (0.0, 0.0))
    monkeypatch.setenv("PLANE_BASE_URL", "http://plane.test")
    return answers, calls


def _post(plane, *scripted):
    answers, calls = plane
    answers.extend(scripted)
    app = FastMCP("t", auth=PlaneHeaderAuthProvider(required_scopes=["read", "write"])).http_app(stateless_http=True)
    with TestClient(app, raise_server_exceptions=False) as client:
        return client.post("/mcp", json=INIT, headers=HEADERS), calls


@pytest.mark.parametrize("status", [401, 403])
def test_rejected_key_is_401(plane, status):
    response, calls = _post(plane, status)
    assert response.status_code == 401
    assert len(calls) == 1


@pytest.mark.parametrize("answer", [502, 503, 429, httpx.ConnectError("refused")])
def test_plane_down_is_503_after_retries(plane, answer):
    response, calls = _post(plane, answer)
    assert response.status_code == 503
    assert response.headers["retry-after"] == "30"
    assert response.json()["error"] == "temporarily_unavailable"
    assert len(calls) == 3


def test_plane_recovering_within_retries_authenticates(plane):
    response, calls = _post(plane, 502, 200)
    assert response.status_code not in (401, 403, 503)
    assert len(calls) == 2
