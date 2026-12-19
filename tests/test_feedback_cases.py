import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("f2c", Path(__file__).parents[1] / "evals" / "feedback_to_cases.py")
f2c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f2c)

CORS = "https://fastapi.tiangolo.com/tutorial/cors/#use-corsmiddleware"


def row(q, rating, **kw):
    return {"question": q, "rating": rating, **kw}


def test_thumbs_up_with_citations_becomes_answerable_case():
    cases, review = f2c.build_cases([row("How do I allow CORS?", "up", cited_urls=[CORS])], set(), None)
    assert review == []
    assert [(c["id"], c["expected_docs"], c["category"]) for c in cases] == [
        ("fb001", ["tutorial/cors.md"], "feedback")
    ]


def test_thumbs_up_on_refusal_becomes_out_of_scope_case():
    cases, _ = f2c.build_cases([row("Best pizza in Rome?", "up", refused=True)], set(), None)
    assert cases[0]["should_refuse"] is True and cases[0]["expected_docs"] == []


def test_thumbs_down_goes_to_review_not_the_suite():
    cases, review = f2c.build_cases([row("Why 422?", "down", comment="wrong page", cited_urls=[CORS])], set(), None)
    assert cases == []
    assert review[0]["comment"] == "wrong page" and review[0]["expected_docs"] == []


def test_latest_feedback_wins_and_known_questions_are_skipped():
    fb = [row("Why 422?", "down"), row("why  422?", "up", cited_urls=[CORS]), row("Known?", "up", cited_urls=[CORS])]
    cases, review = f2c.build_cases(fb, {"known?"}, None)
    assert review == [] and [c["question"] for c in cases] == ["why  422?"]


def test_ids_continue_after_existing_feedback_cases():
    assert f2c._next_id([{"id": "q001"}, {"id": "fb007"}]) == 8
