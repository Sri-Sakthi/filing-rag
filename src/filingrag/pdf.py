"""Page images and words with positions. Falls back to OCR for scanned pages."""

import re
from pathlib import Path

import pdfplumber
import pypdfium2 as pdfium


class Filing:
    """A PDF opened for rendering and text access. All boxes are in PDF points."""

    def __init__(self, path):
        self.path = Path(path)
        self._render = pdfium.PdfDocument(str(path))
        self._text = pdfplumber.open(str(path))

    def __len__(self):
        return len(self._render)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._text.close()
        self._render.close()

    def image(self, index, dpi=150):
        page = self._render[index]
        return page.render(scale=dpi / 72).to_pil().convert("RGB")

    def words(self, index):
        page = self._text.pages[index]
        found = page.extract_words(x_tolerance=1.5, y_tolerance=2, keep_blank_chars=False)
        words = [
            {"text": w["text"], "box": [w["x0"], w["top"], w["x1"], w["bottom"]]} for w in found
        ]
        page.close()
        if not words:
            words = ocr_words(self.image(index, 200), 72 / 200)
        return words


def ocr_words(image, scale=1.0, min_confidence=40):
    """Words found by Tesseract. Returns [] when Tesseract is not installed."""
    import pytesseract

    try:
        data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    except pytesseract.TesseractNotFoundError:
        return []
    words = []
    for i, text in enumerate(data["text"]):
        if text.strip() and float(data["conf"][i]) >= min_confidence:
            x, y, w, h = (data[k][i] * scale for k in ("left", "top", "width", "height"))
            words.append({"text": text.strip(), "box": [x, y, x + w, y + h]})
    return words


def group_lines(words):
    """Group words into text lines, top to bottom, each sorted left to right."""
    lines = []
    for word in sorted(words, key=lambda w: (w["box"][1] + w["box"][3]) / 2):
        middle = (word["box"][1] + word["box"][3]) / 2
        if lines:
            last = lines[-1][-1]["box"]
            height = min(last[3] - last[1], word["box"][3] - word["box"][1])
            if abs(middle - (last[1] + last[3]) / 2) <= 0.5 * height:
                lines[-1].append(word)
                continue
        lines.append([word])
    return [sorted(line, key=lambda w: w["box"][0]) for line in lines]


def line_text(line):
    return " ".join(w["text"] for w in line)


def detect_fiscal_year(filing):
    """Fiscal year from the cover page, e.g. 'For the Fiscal Year Ended June 30, 2025'."""
    for index in range(min(3, len(filing))):
        text = " ".join(w["text"] for w in filing.words(index))
        match = re.search(r"fiscal\s+year\s+ended:?\s+\w+\s+\d{1,2},?\s+(20\d\d)", text, re.I)
        if match:
            return int(match.group(1))
    return None
