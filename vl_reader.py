import json
import re
import socket
import subprocess
import sys
import time
from functools import cache
from urllib.request import urlopen

import pypdfium2
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter
from docling_core.types.doc import (
    BoundingBox,
    ContentLayer,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    TableData,
)
from paddleocr import PaddleOCRVL
from pylatexenc.latex2text import LatexNodes2Text

HOST = "127.0.0.1"
MODEL = "PaddlePaddle/PaddleOCR-VL-1.8"
RENDER_SCALE = 2.0

# The server exits when its stdin closes, which happens however the app ends. mlx-vlm doesn't need
# PyTorch, and is about a third slower when it finds it.
SERVER_CODE = """
import logging, os, sys, threading
sys.modules["torch"] = None
logging.disable(logging.INFO)
from mlx_vlm.server import main
threading.Thread(target=lambda: (sys.stdin.read(), os._exit(0)), daemon=True).start()
main()
"""

PICTURE_LABELS = {"image", "chart", "seal", "header_image", "footer_image"}
TEXT_LABELS = {
    "doc_title": DocItemLabel.TITLE,
    "paragraph_title": DocItemLabel.SECTION_HEADER,
    "figure_title": DocItemLabel.CAPTION,
    "header": DocItemLabel.PAGE_HEADER,
    "footer": DocItemLabel.PAGE_FOOTER,
    "footnote": DocItemLabel.FOOTNOTE,
    "vision_footnote": DocItemLabel.FOOTNOTE,
    "display_formula": DocItemLabel.FORMULA,
}

INLINE_MATH = re.compile(r" *\$ ([^$]*\\[^$]*) \$ *")
STYLED_TEXT = re.compile(r"\\text(?:bf|it)\{([^{}]*)\}")
HYPHENATED = re.compile(r"\b([A-Za-z]+)-([a-z]+)\b")
NUMBER = r"\d[\d,]*(?:\.\d+)?"


@cache
def html_converter() -> DocumentConverter:
    return DocumentConverter(allowed_formats=[InputFormat.HTML])


def parse_table(html: str) -> TableData | None:
    tables = html_converter().convert_string(html, format=InputFormat.HTML).document.tables
    return tables[0].data if tables else None


def repair(text: str, reference: str) -> str:
    """Undo known PaddleOCR-VL slips, using another reader's text of the same page."""
    if INLINE_MATH.search(text):
        text = INLINE_MATH.sub(
            lambda math: f" {LatexNodes2Text().latex_to_text(math[1]).strip()} ", text
        ).strip()
        # PaddleOCR deletes every dollar sign from a block that contains inline math.
        priced = set(re.findall(rf"\$ ?({NUMBER})", reference))
        unpriced = set(re.findall(rf"(?<![$\d.,])(?<!\$ )({NUMBER})", reference))
        text = re.sub(
            rf"(?<![$\d.,]){NUMBER}",
            lambda number: f"${number[0]}" if number[0] in priced - unpriced else number[0],
            text,
        )
    text = STYLED_TEXT.sub(r"\1", text)

    # Words split at a line end keep their hyphen.
    words = set(re.findall(r"[a-z]+(?:-[a-z]+)*", reference.lower()))

    def rejoin(match: re.Match) -> str:
        joined = match[1] + match[2]
        split = match[0].lower() not in words and joined.lower() in words
        return joined if split else match[0]

    return HYPHENATED.sub(rejoin, text)


class VlReader:
    """PaddleOCR-VL, with its language model on the Mac's GPU in a local server process."""

    def __init__(self) -> None:
        with socket.socket() as probe:
            probe.bind((HOST, 0))
            port = probe.getsockname()[1]
        self.url = f"http://{HOST}:{port}/"
        self.server = subprocess.Popen(
            [sys.executable, "-c", SERVER_CODE, "--host", HOST, "--port", str(port),
             "--model", MODEL],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
        )
        self.wait_until_ready()
        self.pipeline = PaddleOCRVL(
            vl_rec_backend="mlx-vlm-server",
            vl_rec_server_url=self.url,
            vl_rec_api_model_name=MODEL,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_ocr_for_image_block=True,
        )

    def wait_until_ready(self) -> None:
        while self.server.poll() is None:
            try:
                with urlopen(f"{self.url}health", timeout=5) as response:
                    health = json.load(response)
            except OSError:
                health = {}
            if health.get("model_ready"):
                return
            if health.get("preload_failures"):
                raise RuntimeError(f"PaddleOCR-VL didn't load: {health['preload_failures']}")
            time.sleep(0.5)
        raise RuntimeError("the PaddleOCR-VL server stopped")

    def read(self, pdf: bytes, references: dict[int, DoclingDocument]) -> dict[int, DoclingDocument]:
        """Read the given pages. Each comes with another reader's version of it, used for repairs."""
        if self.server.poll() is not None:
            raise RuntimeError("the PaddleOCR-VL server stopped")
        with pypdfium2.PdfDocument(pdf) as doc:
            images = [doc[number - 1].render(scale=RENDER_SCALE).to_numpy() for number in references]
        results = self.pipeline.predict(images)
        return {
            number: to_document(result.json["res"], number, reference)
            for (number, reference), result in zip(references.items(), results, strict=True)
        }


def page_text(doc: DoclingDocument) -> str:
    cells = (cell.text for table in doc.tables for cell in table.data.table_cells)
    return "\n".join([*(item.text for item in doc.texts), *cells])


def to_document(result: dict, number: int, reference: DoclingDocument) -> DoclingDocument:
    doc = DoclingDocument(name=reference.name)
    size = reference.pages[number].size
    doc.add_page(number, size)
    scale = size.width / result["width"]
    reference_text = page_text(reference)
    blocks = []
    for block in result["parsing_res_list"]:
        label, text = block["block_label"], block["block_content"].strip()
        if label != "display_formula":
            text = repair(text, reference_text)
        blocks.append((label, text, block["block_bbox"]))
    outside_pictures = {text for label, text, _ in blocks if label not in PICTURE_LABELS}

    for label, text, box in blocks:
        left, top, right, bottom = (edge * scale for edge in box)
        bbox = BoundingBox(
            l=left, t=top, r=right, b=bottom, coord_origin=CoordOrigin.TOPLEFT
        ).to_bottom_left_origin(size.height)

        def prov(text: str = "") -> ProvenanceItem:
            return ProvenanceItem(page_no=number, bbox=bbox, charspan=(0, len(text)))

        if label in PICTURE_LABELS:
            picture = doc.add_picture(prov=prov())
            # Charts and stamps come back without their text.
            lines = text.splitlines() or [
                item.text
                for item in reference.texts
                if item.prov and item.prov[0].bbox.intersection_over_self(bbox) > 0.5
            ]
            for line in lines:
                line = line.strip()
                if line and line not in outside_pictures:
                    doc.add_text(DocItemLabel.TEXT, line, prov=prov(line), parent=picture)
        elif not text:
            continue
        elif label == "table" and (table := parse_table(text)):
            doc.add_table(table, prov=prov())
        else:
            if label == "number":
                at_top = (top + bottom) / 2 < size.height / 2
                kind = DocItemLabel.PAGE_HEADER if at_top else DocItemLabel.PAGE_FOOTER
            else:
                kind = TEXT_LABELS.get(label, DocItemLabel.TEXT)
            furniture = kind in (DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER)
            layer = ContentLayer.FURNITURE if furniture else ContentLayer.BODY
            doc.add_text(kind, text, prov=prov(text), content_layer=layer)
    return doc
