from docops.chunking import chunk_markdown, page_url

PAGE = """\
# Request Body { #request-body }

When you need to send data from a client to your API, you send it as a **request body**.

A request body is data sent by the client to your API. Your API almost always has to send a response body.

## Import Pydantic's `BaseModel` { #import-pydantics-basemodel }

First, you need to import `BaseModel` from `pydantic`:

{* ../../docs_src/body/tutorial001_py310.py hl[2] *}

## Create your data model { #create-your-data-model }

Then you declare your data model as a class that inherits from `BaseModel`.

```python
# This is a comment, not a heading
class Item(BaseModel):
    name: str
    price: float
```

Use standard Python types for all the attributes, the same as with query parameters.
"""


def test_page_url_maps_index_and_pages():
    assert page_url("index.md") == "https://fastapi.tiangolo.com/"
    assert page_url("tutorial/body.md") == "https://fastapi.tiangolo.com/tutorial/body/"
    assert page_url("tutorial/dependencies/index.md") == "https://fastapi.tiangolo.com/tutorial/dependencies/"
    assert page_url("tutorial/body.md", "x") == "https://fastapi.tiangolo.com/tutorial/body/#x"


def test_chunks_keep_title_breadcrumb_and_anchor():
    chunks = chunk_markdown("tutorial/body.md", PAGE, min_chars=50)
    assert chunks, "expected at least one chunk"
    assert all(c.title == "Request Body" for c in chunks)
    model_chunk = next(c for c in chunks if "class Item" in c.text)
    assert model_chunk.heading_path == ["Request Body", "Create your data model"]
    assert model_chunk.url.endswith("/tutorial/body/#create-your-data-model")


def test_code_comment_is_not_treated_as_heading():
    chunks = chunk_markdown("tutorial/body.md", PAGE, min_chars=50)
    assert not any("This is a comment" in " ".join(c.heading_path) for c in chunks)
    assert any("# This is a comment" in c.text for c in chunks)


def test_code_include_directives_are_dropped():
    chunks = chunk_markdown("tutorial/body.md", PAGE, min_chars=50)
    assert not any("{*" in c.text for c in chunks)


def test_short_sections_merge_forward():
    # "Import BaseModel" section is short; it should be carried into the next chunk.
    chunks = chunk_markdown("tutorial/body.md", PAGE, min_chars=120)
    texts = [c.text for c in chunks]
    assert not any(t.strip() == "First, you need to import `BaseModel` from `pydantic`:" for t in texts)
    assert any("import `BaseModel`" in t and "class Item" in t for t in texts)


def test_long_sections_are_split_without_breaking_code_fences():
    para = "word " * 80
    md = "# T\n\n" + "\n\n".join([para] * 10) + "\n\n```python\nx = 1\n\ny = 2\n```\n"
    chunks = chunk_markdown("t.md", md, max_chars=900)
    assert len(chunks) > 1
    assert all(len(c.text) <= 900 + len(para) for c in chunks)
    fenced = [c.text for c in chunks if "```python" in c.text]
    assert fenced and fenced[0].count("```") == 2


def test_chunk_ids_are_stable():
    a = chunk_markdown("tutorial/body.md", PAGE)
    b = chunk_markdown("tutorial/body.md", PAGE)
    assert [c.id for c in a] == [c.id for c in b]
