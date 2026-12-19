from docops.chunking import page_url
from docops.feedback import Feedback, FeedbackStore, doc_path_from_url


def test_doc_path_round_trips_with_page_url():
    for doc in ["tutorial/cors.md", "advanced/events.md", "index.md"]:
        assert doc_path_from_url(page_url(doc, "some-anchor")) == doc


def test_foreign_urls_have_no_doc_path():
    assert doc_path_from_url("https://example.com/tutorial/cors/") is None


def test_store_appends_and_reads_back(tmp_path):
    store = FeedbackStore(tmp_path / "nested" / "fb.jsonl")
    assert store.all() == []
    store.record(Feedback(question="q one?", rating="down", comment="wrong page"))
    store.record(Feedback(question="q two?", rating="up"))
    assert [r["question"] for r in store.all()] == ["q one?", "q two?"]


def test_section_url_resolves_to_index_when_only_that_file_exists(tmp_path):
    (tmp_path / "tutorial").mkdir()
    (tmp_path / "tutorial" / "index.md").write_text("x")
    (tmp_path / "tutorial" / "cors.md").write_text("x")
    assert doc_path_from_url("https://fastapi.tiangolo.com/tutorial/", tmp_path) == "tutorial/index.md"
    assert doc_path_from_url("https://fastapi.tiangolo.com/tutorial/cors/", tmp_path) == "tutorial/cors.md"
