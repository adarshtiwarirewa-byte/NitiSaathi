from backend.app.services import vector_store


class FakeEmbeddingBatch:
    def __init__(self, rows):
        self.rows = rows

    def tolist(self):
        return self.rows


class FakeEmbeddingModel:
    def encode(self, texts, **_kwargs):
        return FakeEmbeddingBatch([[1.0, 0.0] for _ in texts])


def _sample_chunks(document_id="test-document-001"):
    return [
        {
            "chunk_id": "test-chunk-001",
            "document_id": document_id,
            "filename": "sample.pdf",
            "page_number": 1,
            "text": "Farmers receive financial assistance from the government.",
            "word_count": 8,
        },
        {
            "chunk_id": "test-chunk-002",
            "document_id": document_id,
            "filename": "sample.pdf",
            "page_number": 2,
            "text": "Eligible farmers can apply for government financial benefits.",
            "word_count": 9,
        },
    ]


def test_vector_store_indexes_and_deletes_only_target_document(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(vector_store, "CHROMA_DIR", tmp_path / "chroma")
    monkeypatch.setattr(
        vector_store,
        "get_embedding_model",
        lambda: FakeEmbeddingModel(),
    )

    result = vector_store.index_chunks(_sample_chunks())
    collection = vector_store.get_collection()

    assert result["success"] is True
    assert result["indexed_chunks"] == 2
    assert collection.count() == 2

    deleted = vector_store.delete_document_chunks("test-document-001")

    assert deleted == 2
    assert collection.count() == 0


def test_delete_document_chunks_preserves_other_documents(monkeypatch, tmp_path):
    monkeypatch.setattr(vector_store, "CHROMA_DIR", tmp_path / "chroma")
    monkeypatch.setattr(
        vector_store,
        "get_embedding_model",
        lambda: FakeEmbeddingModel(),
    )
    chunks = _sample_chunks("document-to-delete") + [
        {
            "chunk_id": "other-chunk",
            "document_id": "keep-this-document",
            "filename": "keep.pdf",
            "page_number": 1,
            "text": "This passage belongs to another policy.",
            "word_count": 6,
        }
    ]
    vector_store.index_chunks(chunks)

    deleted = vector_store.delete_document_chunks("document-to-delete")

    remaining = vector_store.get_collection().get(
        where={"document_id": "keep-this-document"},
        include=["metadatas"],
    )
    assert deleted == 2
    assert remaining["ids"] == ["other-chunk"]
