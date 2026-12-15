import pytest

from docvault_rag.ingest.parsers import UnsupportedDocumentError, detect_mime, parse
from tests.pdfgen import make_pdf


def test_markdown_keeps_heading_breadcrumbs():
    md = b"""# Employee Handbook

Intro paragraph.

## Leave
### Parental leave
Parents get 16 weeks.

```
# not a heading inside a fence
```

## Expenses
Submit receipts within 30 days.
"""
    doc = parse("handbook.md", md)
    assert doc.title == "Employee Handbook"
    by_text = {b.text.splitlines()[0]: b.headings for b in doc.blocks}
    assert by_text["Intro paragraph."] == ()
    assert by_text["Parents get 16 weeks."] == ("Leave", "Parental leave")
    assert by_text["```"] == ("Leave", "Parental leave")
    assert by_text["Submit receipts within 30 days."] == ("Expenses",)


def test_html_strips_scripts_and_tracks_headings():
    html = b"""<html><head><title>Policy</title><style>p{}</style></head><body>
    <nav>Home | About</nav><h1>Refund policy</h1><p>Refunds within <b>14 days</b>.</p>
    <h2>Exceptions</h2><ul><li>Gift cards</li><li>Sale items</li></ul>
    <script>alert('x')</script></body></html>"""
    doc = parse("policy.html", html)
    assert doc.title == "Policy"
    texts = [(b.text, b.headings) for b in doc.blocks]
    assert ("Refunds within 14 days.", ("Refund policy",)) in texts
    assert ("Gift cards", ("Refund policy", "Exceptions")) in texts
    assert not any("alert" in t or "Home" in t for t, _ in texts)


def test_pdf_pages_furniture_and_hyphenation():
    regions = ["northern", "southern", "eastern", "western"]
    pages = []
    for n, region in enumerate(regions, start=1):
        pages.append(
            [
                "ACME Corp - Annual Report 2026",
                f"This section discusses the {region} revenue figures and the opera-",
                f"ting margin across every product line we sold in the {region} region,",
                "with notes on currency effects.",
                f"Headcount in the {region} offices grew modestly this year while",
                f"{region} costs fell.",
                f"Page {n} of 4",
            ]
        )
    doc = parse("report.pdf", make_pdf(pages, title="Annual Report"))
    assert doc.title == "Annual Report"
    assert doc.page_count == 4
    text = doc.text
    assert "ACME Corp" not in text  # running header removed
    assert "Page 1 of 4" not in text  # page numbers removed
    assert "operating margin" in text  # hyphenation across lines repaired
    assert {b.page for b in doc.blocks} == {1, 2, 3, 4}
    first = [b for b in doc.blocks if b.page == 1]
    assert [b.text for b in first] == [
        "This section discusses the northern revenue figures and the operating margin "
        "across every product line we sold in the northern region, with notes on currency effects.",
        "Headcount in the northern offices grew modestly this year while northern costs fell.",
    ]


def test_pdf_detected_by_magic_bytes_not_extension():
    data = make_pdf([["Hello from a PDF."]])
    assert detect_mime("notes.txt", data) == "application/pdf"


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("image.png", b"\x89PNG....", "unsupported file type"),
        ("empty.txt", b"   \n\n  ", "no extractable text"),
        ("scan.pdf", make_pdf([[]]), "no text layer"),
        ("broken.pdf", b"%PDF-1.4 garbage", "PDF"),
    ],
)
def test_unsupported_inputs(name, data, message):
    with pytest.raises(UnsupportedDocumentError, match=message):
        parse(name, data)


def test_text_paragraphs_unwrap_lines():
    doc = parse("notes.txt", b"first line\nwraps here.\n\nSecond paragraph.")
    assert [b.text for b in doc.blocks] == ["first line wraps here.", "Second paragraph."]


def test_pdf_numbered_headings_become_breadcrumbs():
    from pathlib import Path

    data = (Path(__file__).parents[1] / "examples" / "corpus" / "travel-policy.pdf").read_bytes()
    doc = parse("travel-policy.pdf", data)
    assert doc.title == "Travel and Expenses Policy"
    sections = {(b.headings, b.page) for b in doc.blocks}
    assert sections == {
        (("1. Booking travel",), 1),
        (("2. Hotels and meals",), 2),
        (("3. Expense claims",), 3),
    }
    assert not any("Northwind Labs - Travel" in b.text for b in doc.blocks)
