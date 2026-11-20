from __future__ import annotations

import pytest

from test_tool.web import app


@pytest.fixture
def client(monkeypatch):
    from test_tool import web as web_mod

    monkeypatch.setattr(web_mod, "_WEB_ACCESS_TOKEN", "test-token-123")
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


@pytest.fixture
def open_client(monkeypatch):
    from test_tool import web as web_mod

    monkeypatch.setattr(web_mod, "_WEB_ACCESS_TOKEN", "")
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


class TestAccessTokenAuth:
    def test_home_without_token_returns_login_page(self, client):
        resp = client.get("/", headers={"Accept": "text/html"})
        assert resp.status_code == 401
        assert b"auth_login" in resp.data or "访问验证".encode() in resp.data

    def test_home_with_valid_query_token(self, client):
        # 首次带 token 访问：302 重定向到干净 URL 并种 Cookie
        resp = client.get("/?token=test-token-123", headers={"Accept": "text/html"})
        assert resp.status_code == 302
        assert "web_access_token=test-token-123" in resp.headers.get("Set-Cookie", "")

        # 跟随重定向（Cookie 已带上）：正常访问
        resp = client.get("/", headers={"Accept": "text/html"})
        assert resp.status_code == 200

    def test_page_token_seeds_cookie_without_accept_header(self, client):
        """无 Accept 头（如 curl/部分客户端）访问页面也应种 Cookie，不再依赖 Accept 启发式"""
        resp = client.get("/?token=test-token-123")
        assert resp.status_code == 302
        assert "web_access_token=test-token-123" in resp.headers.get("Set-Cookie", "")

        # 种上 Cookie 后，无任何凭证头的 POST 也能通过
        resp = client.post("/agent-chat", data={"message": "hi"})
        assert resp.status_code != 401

    def test_api_path_with_token_does_not_redirect(self, client):
        """API 路径带 token 直接放行（不 302），保持 JSON 语义"""
        resp = client.get("/agent-history?session_id=x&token=test-token-123")
        assert resp.status_code in (200, 400)

    def test_query_token_keeps_cookie_for_subsequent_fetch(self, client):
        # 模拟 fetch（JSON 请求）带 Cookie：不再 401
        client.get("/?token=test-token-123", headers={"Accept": "text/html"})
        resp = client.post("/agent-chat", data={"message": "hi"})
        assert resp.status_code != 401

    def test_api_without_token_401_json(self, client):
        resp = client.get("/agent-history?session_id=x")
        assert resp.status_code == 401
        assert resp.get_json()["success"] is False

    def test_api_with_bearer_token(self, client):
        resp = client.get(
            "/agent-history?session_id=x",
            headers={"Authorization": "Bearer test-token-123"},
        )
        assert resp.status_code != 401

    def test_api_with_x_access_token_header(self, client):
        resp = client.get(
            "/agent-history?session_id=x",
            headers={"X-Access-Token": "test-token-123"},
        )
        assert resp.status_code != 401

    def test_wrong_token_rejected(self, client):
        resp = client.get("/?token=wrong-token", headers={"Accept": "text/html"})
        assert resp.status_code == 401

    def test_login_sets_cookie(self, client):
        resp = client.post(
            "/auth/login",
            json={"token": "test-token-123"},
        )
        assert resp.get_json()["success"] is True
        assert "web_access_token=test-token-123" in resp.headers.get("Set-Cookie", "")

        # 带 Cookie 后可正常访问
        resp = client.get("/", headers={"Accept": "text/html"})
        assert resp.status_code == 200

    def test_login_wrong_token_401(self, client):
        resp = client.post("/auth/login", json={"token": "bad"})
        assert resp.status_code == 401

    def test_no_token_configured_skips_auth(self, open_client):
        resp = open_client.get("/", headers={"Accept": "text/html"})
        assert resp.status_code == 200
