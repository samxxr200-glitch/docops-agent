from docops.answer import citations_from_markers, numbered_sources
from docops.retrieval import Hit


def hit(n: int) -> Hit:
    return Hit(
        score=1.0 - n / 10,
        doc_path=f"tutorial/p{n}.md",
        title=f"Page {n}",
        breadcrumb=f"Page {n} > Section",
        url=f"https://fastapi.tiangolo.com/tutorial/p{n}/#section",
        text=f"Body text for page {n}.",
    )


HITS = [hit(1), hit(2), hit(3)]


def test_numbered_sources_is_one_based_and_ordered():
    block = numbered_sources(HITS)
    assert block.startswith("[1] Page 1 > Section")
    assert "[2] Page 2 > Section" in block
    assert "[3] Page 3 > Section" in block


def test_markers_map_to_hits_in_order_without_duplicates():
    text = "Do X [2]. Also see [1]. And again [2] for detail."
    cites = citations_from_markers(text, HITS)
    assert [c.url for c in cites] == [HITS[1].url, HITS[0].url]


def test_out_of_range_markers_are_ignored():
    text = "This cites [9] and [0] and [2]."
    cites = citations_from_markers(text, HITS)
    assert [c.title for c in cites] == ["Page 2 > Section"]


def test_no_markers_gives_no_citations():
    assert citations_from_markers("A plain answer with no markers.", HITS) == []
