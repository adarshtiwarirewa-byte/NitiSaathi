from fastapi.testclient import TestClient

from backend.app import main


def test_health_distinguishes_api_from_feature_configuration(monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "sarvam")
    monkeypatch.setattr(main, "missing_model_paths", lambda: ["missing/model"])

    response = TestClient(main.app).get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "healthy"
    assert payload["capabilities"] == {
        "pdf_language_detection": False,
        "document_answers": False,
        "web_research": False,
        "text_to_speech": False,
    }


def test_health_reports_configured_features_without_returning_keys(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test-sarvam-key")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("LLM_PROVIDER", "sarvam")
    monkeypatch.setattr(main, "missing_model_paths", lambda: [])

    payload = TestClient(main.app).get("/health").json()

    assert all(payload["capabilities"].values())
    assert "test-sarvam-key" not in str(payload)
    assert "test-gemini-key" not in str(payload)
