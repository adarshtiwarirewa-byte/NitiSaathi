from backend.app.services import retrieval


class FakeEmbeddingBatch:
    def tolist(self):
        return [[0.25, 0.75]]


class FakeEmbeddingModel:
    def encode(self, texts, **kwargs):
        assert texts == ["query: Who can apply?"]
        assert kwargs["normalize_embeddings"] is True
        assert kwargs["convert_to_numpy"] is True
        return FakeEmbeddingBatch()


class FakeCollection:
    def count(self):
        return 3

    def query(self, **kwargs):
        assert kwargs["query_embeddings"] == [[0.25, 0.75]]
        assert kwargs["n_results"] == 3
        assert kwargs["where"] == {"document_id": "document-123"}
        return {
            "documents": [["supported", "too distant"]],
            "metadatas": [[
                {
                    "document_id": "document-123",
                    "filename": "policy.pdf",
                    "page_number": 4,
                    "language_label": "hin_Deva",
                    "language_code": "hin",
                    "script": "Deva",
                    "detection_model": "IndicLID-FTN",
                    "detection_raw_score": 0.98,
                    "latin_ratio": 0.0,
                },
                {
                    "document_id": "document-123",
                    "filename": "policy.pdf",
                    "page_number": 5,
                },
            ]],
            "distances": [[0.12, 0.7]],
        }


def test_retrieval_maps_relevant_results_and_discards_distant_results(monkeypatch):
    monkeypatch.setattr(retrieval, "get_embedding_model", FakeEmbeddingModel)
    monkeypatch.setattr(retrieval, "get_collection", FakeCollection)

    results = retrieval.search_documents(
        question="Who can apply?",
        top_k=5,
        document_id="document-123",
    )

    assert results == [{
        "text": "supported",
        "document_id": "document-123",
        "filename": "policy.pdf",
        "page_number": 4,
        "distance": 0.12,
        "language_label": "hin_Deva",
        "language_code": "hin",
        "script": "Deva",
        "detection_model": "IndicLID-FTN",
        "detection_raw_score": 0.98,
        "latin_ratio": 0.0,
    }]


def test_empty_question_returns_without_touching_models(monkeypatch):
    def unexpected_call():
        raise AssertionError("Empty questions should not load retrieval dependencies")

    monkeypatch.setattr(retrieval, "get_embedding_model", unexpected_call)
    monkeypatch.setattr(retrieval, "get_collection", unexpected_call)

    assert retrieval.search_documents("  ") == []
