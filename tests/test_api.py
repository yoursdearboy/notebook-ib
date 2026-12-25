import json
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from pypdf import PdfWriter

from notebook.api import _source_event, _stream, create_app
from notebook.config import Config
from notebook.rag import build_references


def test_models_list_uses_friendly_name_and_preserves_api_id() -> None:
    response = TestClient(create_app(Config())).get("/v1/models")

    assert response.status_code == 200
    assert response.json()["data"][0]["id"] == "notebook-rag"
    assert response.json()["data"][0]["name"] == "Bioinformatics Institute"


def test_pdf_citation_embeds_the_full_document_at_the_cited_page(tmp_path, monkeypatch):
    monkeypatch.setenv("NOTEBOOK_ASSETS_ROOT", str(tmp_path))
    monkeypatch.setenv("NOTEBOOK_ASSETS_BASE_URL", "https://chat.example.com")
    monkeypatch.setenv("NOTEBOOK_ASSETS_LINK_SECRET", "test-only")
    pdf = tmp_path / "source notes.pdf"
    writer = PdfWriter()
    for _ in range(3):
        writer.add_blank_page(width=300, height=400)
    writer.write(pdf)
    reference = build_references(
        [Document(page_content="Evidence", metadata={"source": str(pdf), "page": 2})]
    )[0]

    citation = _source_event(reference)["data"]
    url = urlsplit(citation["source"].get("embed_url", ""))
    assert url.netloc == "chat.example.com"
    assert url.path == "/citation-assets/view"
    args = parse_qs(url.query)
    assert args["page"] == ["2"]
    assert args["asset"] == ["/citation-assets/files/source%20notes.pdf"]
    assert len(args["sig"][0]) == 64
    assert citation["document"] == ["Evidence"]

    client = TestClient(create_app(Config()))
    assert client.get(url.path).status_code == 404
    assert (
        client.get(args["asset"][0], params={"sig": args["sig"][0]}).status_code == 404
    )
    assert client.get("/citation-pdf").status_code == 404


def test_chunks_from_the_same_page_remain_distinct_citations(tmp_path):
    metadata = {"source": str(tmp_path / "source.pdf"), "page": 2}
    references = build_references(
        [Document(page_content=text, metadata=metadata) for text in ("First", "Second")]
    )
    # Open WebUI groups source events by metadata.source.
    keys = [_source_event(ref)["data"]["metadata"][0]["source"] for ref in references]
    assert keys[0] != keys[1]


def test_pdf_outside_configured_folder_remains_a_text_citation(tmp_path, monkeypatch):
    root = tmp_path / "documents"
    root.mkdir()
    monkeypatch.setenv("NOTEBOOK_ASSETS_ROOT", str(root))
    monkeypatch.setenv("NOTEBOOK_ASSETS_BASE_URL", "http://testserver")
    monkeypatch.setenv("NOTEBOOK_ASSETS_LINK_SECRET", "test-only")
    pdf = tmp_path / "outside.pdf"
    pdf.touch()
    symlink = root / "linked.pdf"
    symlink.symlink_to(pdf)
    for path in (pdf, symlink, root / "missing.pdf"):
        reference = build_references(
            [
                Document(
                    page_content="Evidence", metadata={"source": str(path), "page": 2}
                )
            ]
        )[0]
        citation = _source_event(reference)["data"]
        assert "embed_url" not in citation["source"]
        assert citation["document"] == ["Evidence"]


def test_relative_source_is_resolved_against_assets_root(tmp_path, monkeypatch):
    monkeypatch.setenv("NOTEBOOK_ASSETS_ROOT", str(tmp_path))
    monkeypatch.setenv("NOTEBOOK_ASSETS_BASE_URL", "https://chat.example.com")
    monkeypatch.setenv("NOTEBOOK_ASSETS_LINK_SECRET", "test-only")
    (tmp_path / "sub").mkdir()
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=400)
    writer.write(tmp_path / "sub" / "doc.pdf")
    reference = build_references(
        [Document(page_content="Evidence", metadata={"source": "sub/doc.pdf", "page": 1})]
    )[0]

    assert reference["path"] == "sub/doc.pdf"
    source = _source_event(reference)["data"]["source"]
    args = parse_qs(urlsplit(source["embed_url"]).query)
    assert args["asset"] == ["/citation-assets/files/sub/doc.pdf"]


def test_title_names_the_citation_and_the_viewer_link(tmp_path, monkeypatch):
    monkeypatch.setenv("NOTEBOOK_ASSETS_ROOT", str(tmp_path))
    monkeypatch.setenv("NOTEBOOK_ASSETS_BASE_URL", "https://chat.example.com")
    monkeypatch.setenv("NOTEBOOK_ASSETS_LINK_SECRET", "test-only")
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=400)
    writer.write(tmp_path / "a.pdf")
    reference = build_references(
        [
            Document(
                page_content="E",
                metadata={"source": "a.pdf", "page": 1, "title": "Annual report"},
            )
        ]
    )[0]

    citation = _source_event(reference)["data"]
    assert citation["source"]["name"] == "Annual report"
    args = parse_qs(urlsplit(citation["source"]["embed_url"]).query)
    assert args["title"] == ["Annual report"]


@pytest.mark.parametrize(
    ("reply", "answer", "pages"),
    [
        (
            "Четвертичная [3], третичная [2], снова [3].",
            "Четвертичная [1], третичная [2], снова [1].",
            ["17", "16"],
        ),
        ("INSUFFICIENT_EVIDENCE", None, []),
    ],
)
def test_streamed_citation_pages(tmp_path, monkeypatch, reply, answer, pages):
    monkeypatch.setenv("NOTEBOOK_ASSETS_ROOT", str(tmp_path))
    monkeypatch.setenv("NOTEBOOK_ASSETS_BASE_URL", "http://testserver")
    monkeypatch.setenv("NOTEBOOK_ASSETS_LINK_SECRET", "test-only")
    (tmp_path / "bio.pdf").touch()
    documents = [
        Document(page_content=f"page {page}", metadata={"source": "bio.pdf", "page": page})
        for page in (15, 16, 17)
    ]

    class Model:
        def invoke(self, prompt):
            return reply

    monkeypatch.setattr("notebook.api.init_embeddings", lambda model: None)
    monkeypatch.setattr("notebook.api.init_chat_model", lambda model: Model())
    monkeypatch.setattr(
        "notebook.api.IndexStore.search", lambda self, question, k: documents
    )

    with TestClient(create_app(Config())) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Уровни структуры белка?"}],
                "stream": True,
            },
        )

    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: {")
    ]
    sources = [e["event"]["data"]["source"] for e in events if "event" in e]
    content = "".join(e["choices"][0]["delta"].get("content", "") for e in events)
    assert [parse_qs(urlsplit(s["embed_url"]).query)["page"][0] for s in sources] == pages
    assert all("bio.pdf" in s["id"] for s in sources)
    if answer:
        assert content == answer
    else:
        assert "недостаточно" in content


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        (None, ["bio.pdf (page 11)", "bio.pdf (page 11) · 2", "bio.pdf (page 12)"]),
        ("Campbell", ["Campbell", "Campbell · 2", "Campbell · 3"]),
    ],
)
def test_streamed_source_names_are_unique_per_passage(title, expected):
    # Open WebUI numbers inline [n] markers by distinct source name.
    documents = [
        Document(
            page_content=text,
            metadata={"source": "bio.pdf", "page": page, "title": title},
        )
        for text, page in (("a", 11), ("b", 11), ("c", 12))
    ]

    events = [
        json.loads(line.removeprefix("data: "))
        for line in _stream("id", 0, "answer", build_references(documents))
        if line.startswith("data: {")
    ]

    sources = [e["event"]["data"] for e in events if "event" in e]
    assert [s["source"]["name"] for s in sources] == expected
    assert [s["metadata"][0]["name"] for s in sources] == expected
