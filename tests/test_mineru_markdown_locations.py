from types import SimpleNamespace

from eke_ocr_local.mineru.markdown_locations import markdown_locations


def test_repeated_blocks_match_in_page_order_with_utf16_offsets():
    box = (0.1, 0.2, 0.8, 0.3)
    pages = [
        SimpleNamespace(page_idx=0, blocks=[
            SimpleNamespace(bbox=box, text="# Report 📄"),
            SimpleNamespace(bbox=box, text="Repeated text"),
        ]),
        SimpleNamespace(page_idx=1, blocks=[SimpleNamespace(bbox=box, text="Repeated text")]),
    ]
    markdown = "# Report 📄\n\nRepeated text\n\nRepeated text"
    locations = markdown_locations(markdown, pages, lambda block: block.text)

    assert [(item.start, item.end, item.page) for item in locations] == [
        (0, 11, 1), (13, 26, 1), (28, 41, 2)
    ]
    assert all(item.bbox == box for item in locations)
    assert markdown_locations("Repeated text", pages, lambda block: block.text) == ()
