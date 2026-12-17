import json
import logging
import os
import re
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from itertools import groupby
from pathlib import Path
from urllib.parse import unquote

import pypdfium2
from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.exceptions import ConversionError
from docling_core.types.doc import ContentLayer, DoclingDocument, PictureItem, TableItem

from vl_reader import VlReader, page_text

HOST = "127.0.0.1"
PORT = int(os.environ.get("PORT", 3456))
INDEX = Path(__file__).with_name("index.html")

log = logging.getLogger("pdf-to-json")

# Below this, a page's text layer is treated as absent (it may hold only a stamp or page number).
MIN_TEXT_LAYER_CHARS = 50

# PaddleOCR-VL reads scans best but sometimes drops most of a page without an error. Below this
# share of the text Docling found, Docling's version of the page is used instead.
MIN_VL_TEXT_SHARE = 0.9

SECTION_NUMBER = re.compile(r"(?:section|chapter|part)\s+(\w+)", re.IGNORECASE)
NUMBERED_HEADING = re.compile(r"(\d{1,3}(?:\.\d{1,3})*)[.:)]?\s+(\S.*)")
# A short heading that appears this often labels the text after it (as "Note" or "Rule" do)
# instead of starting a section.
MIN_LABEL_REPEATS = 3
SENTENCE_END = tuple('.!?:;"”’)')


def make_converter(full_page_ocr: bool) -> DocumentConverter:
    ocr_options = RapidOcrOptions(
        force_full_page_ocr=full_page_ocr,
        scale=2.0,
        # The line classifier turns some upright lines upside down, which garbles them.
        # detect_orientation covers pages that really are rotated.
        use_cls=False,
        detect_orientation=True,
    )
    return DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=PdfPipelineOptions(do_ocr=True, ocr_options=ocr_options)
            )
        },
    )


# Full-page OCR reads scans best but discards a page's own text, so it's only for pages without any.
text_converter = make_converter(full_page_ocr=False)
scan_converter = make_converter(full_page_ocr=True)
vl_reader: VlReader | None = None
# The converters' models are shared, so conversions run one at a time.
converter_lock = threading.Lock()


def table_rows(table: TableItem) -> list[list[str]]:
    return [[cell.text for cell in row] for row in table.data.grid]


def to_block(item) -> dict | None:
    if not item.prov:
        return None
    if isinstance(item, TableItem):
        return {"type": "table", "rows": table_rows(item)}
    if isinstance(item, PictureItem):
        return {"type": "picture"}
    if getattr(item, "text", ""):
        return {"type": item.label.value, "text": item.text}
    return None


def by_page(doc: DoclingDocument, file_name: str) -> dict:
    pages = {number: {"page": number, "content": []} for number in sorted(doc.pages)}
    items = doc.iterate_items(
        # Docling skips text inside pictures and page headers/footers unless asked.
        traverse_pictures=True,
        included_content_layers={ContentLayer.BODY, ContentLayer.FURNITURE},
    )
    for item, _ in items:
        if block := to_block(item):
            pages[item.prov[0].page_no]["content"].append(block)
    return {"file": file_name, "pages": list(pages.values())}


def is_short(text: str) -> bool:
    return len(text.split()) <= 3 and not text.endswith(SENTENCE_END)


def add_content(content: list[dict], block: dict) -> None:
    """Add a block, rejoining a paragraph that a page break or picture split in two."""
    if block["type"] == "text" and block["text"][:1].islower():
        for earlier in reversed(content):
            if earlier["type"] == "text":
                if not earlier["text"].endswith(SENTENCE_END):
                    earlier["text"] += " " + block["text"]
                    return
                break
            if earlier["type"] not in ("picture", "caption"):
                break
    content.append(block)


def by_section(doc: DoclingDocument, file_name: str) -> dict:
    result = {"file": file_name, "title": None, "intro": [], "sections": []}
    items = [
        (item, block)
        for item, _ in doc.iterate_items(
            traverse_pictures=True, included_content_layers={ContentLayer.BODY}
        )
        if (block := to_block(item))
    ]
    picture_blocks = {}
    in_picture = set()
    for item, block in items:
        if block["type"] == "picture":
            picture_blocks[item.self_ref] = block
        elif item.parent and item.parent.cref in picture_blocks:
            picture_blocks[item.parent.cref].setdefault("labels", []).append(block["text"])
            in_picture.add(item.self_ref)
    short_texts = Counter(
        block["text"]
        for item, block in items
        if item.self_ref not in in_picture and is_short(block.get("text", "."))
    )

    section = None
    number = None
    number_block = None
    label_block = None
    for item, block in items:
        if item.self_ref in in_picture:
            continue
        kind, text = block["type"], block.get("text", "")
        content = section["content"] if section else result["intro"]
        if kind in ("section_header", "title"):
            text = " ".join(text.split())
        if kind == "picture":
            add_content(content, block)
        elif kind == "title" and result["title"] is None and section is None:
            result["title"] = text
        elif match := SECTION_NUMBER.fullmatch(text):
            number = match[1]
            number_block = block
        elif is_short(text) and short_texts[text] >= MIN_LABEL_REPEATS:
            label_block = block
        elif kind in ("section_header", "title"):
            if number is None and (match := NUMBERED_HEADING.fullmatch(text)):
                number, text = match[1], match[2]
            section = {"number": number, "title": text, "pages": [], "content": []}
            result["sections"].append(section)
            number = None
        else:
            # A number or label not followed by what it introduces is kept as ordinary content.
            if number is not None:
                content.append(number_block)
                number = None
            key = label_block and re.sub(r"\W+", "_", label_block["text"].lower()).strip("_")
            if section and key and key not in section and kind in ("text", "list_item"):
                section[key] = text
            else:
                if label_block:
                    content.append(label_block)
                add_content(content, block)
            label_block = None
        if section and item.prov[0].page_no not in section["pages"]:
            section["pages"].append(item.prov[0].page_no)
    content = section["content"] if section else result["intro"]
    content += [block for block in (number_block if number else None, label_block) if block]
    for section in result["sections"]:
        section["content"] = section.pop("content")
    return result


def scanned_pages(pdf: bytes) -> list[bool]:
    with pypdfium2.PdfDocument(pdf) as doc:
        return [
            len(page.get_textpage().get_text_bounded().strip()) < MIN_TEXT_LAYER_CHARS
            for page in doc
        ]


def text_length(doc: DoclingDocument) -> int:
    return sum(char.isalnum() for char in page_text(doc))


def pick_scan_versions(
    pdf: bytes, pages: dict[int, DoclingDocument], warnings: list[str]
) -> list[DoclingDocument]:
    """Replace Docling's version of each scanned page with PaddleOCR-VL's, unless that lost text."""
    try:
        if vl_reader is None:
            raise RuntimeError("PaddleOCR-VL isn't loaded")
        vl_pages = vl_reader.read(pdf, pages)
    except Exception:
        log.exception("PaddleOCR-VL failed")
        warnings.append("PaddleOCR-VL failed, so scanned pages were read with the backup reader.")
        return list(pages.values())
    picked = []
    for number, page in pages.items():
        if text_length(vl_pages[number]) >= MIN_VL_TEXT_SHARE * text_length(page):
            picked.append(vl_pages[number])
        else:
            picked.append(page)
            warnings.append(
                f"Page {number} was read with the backup reader because PaddleOCR-VL missed text."
            )
    return picked


def convert(pdf: bytes, file_name: str) -> dict:
    documents = []
    warnings = []

    def read_with(converter: DocumentConverter, first: int, last: int) -> DoclingDocument:
        result = converter.convert(
            DocumentStream(name=file_name, stream=BytesIO(pdf)), page_range=(first, last)
        )
        for error in result.errors:
            warnings.append(f"Some parts couldn't be read: {error.error_message}")
        return result.document

    with converter_lock:
        pages = enumerate(scanned_pages(pdf), start=1)
        for is_scan, group in groupby(pages, key=lambda page: page[1]):
            numbers = [number for number, _ in group]
            if is_scan:
                # One at a time, because Docling merges paragraphs that run over a page break.
                scans = {number: read_with(scan_converter, number, number) for number in numbers}
                documents += pick_scan_versions(pdf, scans, warnings)
            else:
                documents.append(read_with(text_converter, numbers[0], numbers[-1]))
    document = documents[0] if len(documents) == 1 else DoclingDocument.concatenate(documents)
    return {
        "content": by_section(document, file_name),
        "pages": by_page(document, file_name),
        "full": document.export_to_dict(),
        "warnings": warnings,
    }


class Handler(BaseHTTPRequestHandler):
    def send_body(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status: int, data: dict) -> None:
        self.send_body(status, "application/json", json.dumps(data, ensure_ascii=False).encode())

    def do_GET(self) -> None:
        if self.path == "/":
            self.send_body(200, "text/html", INDEX.read_bytes())
        else:
            self.send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        pdf = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path != "/convert":
            self.send_json(404, {"error": "Not found"})
            return
        file_name = unquote(self.headers.get("X-File-Name", "document.pdf"))
        try:
            self.send_json(200, convert(pdf, file_name))
        except (ConversionError, pypdfium2.PdfiumError) as err:
            log.warning("%s", err)
            self.send_json(422, {"error": "it may be damaged, password-protected or not a PDF."})
        except Exception:
            log.exception("Conversion failed")
            self.send_json(500, {"error": "something went wrong. Details are in the terminal."})


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    print("Loading models (the first run downloads about 3 GB)…", flush=True)
    for converter in (text_converter, scan_converter):
        converter.initialize_pipeline(InputFormat.PDF)
    try:
        vl_reader = VlReader()
    except Exception:
        log.exception("PaddleOCR-VL didn't start, so scans will be read with the backup reader")
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"PDF to JSON running at http://{HOST}:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
