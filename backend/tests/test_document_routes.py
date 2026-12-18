import json
from uuid import uuid4

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend.app.api import documents
from backend.app.main import app


def test_document_page_rejects_non_uuid_ids():
    with pytest.raises(HTTPException) as error:
        documents.get_document_page("..\\..\\outside", 1)
    assert error.value.status_code == 404


def test_document_file_uses_canonical_uuid_paths(monkeypatch, tmp_path):
    document_id = str(uuid4())
    uploads = tmp_path / "uploads"
    processed = tmp_path / "processed"
    uploads.mkdir()
    processed.mkdir()
    (uploads / f"{document_id}.pdf").write_bytes(b"%PDF-test")
    (processed / f"{document_id}.json").write_text(
        json.dumps({"original_filename": "policy.pdf"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(documents, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(documents, "PROCESSED_DIR", processed)

    response = TestClient(app).get(f"/documents/{document_id}/file")

    assert response.status_code == 200
    assert response.content == b"%PDF-test"
    assert response.headers["content-disposition"].endswith('filename="policy.pdf"')


def test_delete_document_removes_files_and_vectors(monkeypatch, tmp_path):
    document_id = str(uuid4())
    uploads = tmp_path / "uploads"
    processed = tmp_path / "processed"
    uploads.mkdir()
    processed.mkdir()
    paths = [
        uploads / f"{document_id}.pdf",
        processed / f"{document_id}.json",
        processed / f"{document_id}_chunks.json",
    ]
    for path in paths:
        path.write_text("local test data", encoding="utf-8")

    deleted_ids = []
    monkeypatch.setattr(documents, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(documents, "PROCESSED_DIR", processed)
    monkeypatch.setattr(
        documents,
        "delete_document_chunks",
        lambda value: deleted_ids.append(value) or 2,
    )

    response = TestClient(app).delete(f"/documents/{document_id}")

    assert response.status_code == 200
    assert response.json()["deleted_indexed_chunks"] == 2
    assert deleted_ids == [document_id]
    assert all(not path.exists() for path in paths)


def test_delete_document_rejects_invalid_id():
    response = TestClient(app).delete("/documents/not-a-uuid")
    assert response.status_code == 404
