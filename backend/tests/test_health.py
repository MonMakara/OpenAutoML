"""Tests for root and health check API endpoints."""

from fastapi.testclient import TestClient

from app.core.config import APP_NAME, APP_VERSION
from app.main import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    body = response.json()
    assert body["version"] == APP_VERSION
    assert body["health"] == "/api/health"
    assert body["docs"] == "/docs"


def test_health_check_endpoint():
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "app": APP_NAME,
        "version": APP_VERSION,
    }
