"""Download the filings listed in data/filings.json as PDFs."""

import json
import shutil
import subprocess
from pathlib import Path

import requests

MAC_SOFFICE = "/Applications/LibreOffice.app/Contents/MacOS/soffice"


def read_manifest(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def download(entry, folder):
    """Fetch one filing. Word files are converted to PDF with LibreOffice."""
    target = Path(folder) / entry["file"]
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    reply = requests.get(entry["url"], timeout=120)
    reply.raise_for_status()
    if reply.content.startswith(b"%PDF"):
        target.write_bytes(reply.content)
        return target
    if not reply.content.startswith(b"PK"):
        raise RuntimeError(f"{entry['url']} is neither a PDF nor a Word file")

    office = shutil.which("soffice") or (MAC_SOFFICE if Path(MAC_SOFFICE).exists() else None)
    word = target.with_suffix(".docx")
    word.write_bytes(reply.content)
    if not office:
        raise RuntimeError(
            f"Saved {word}. Install LibreOffice, or open it in Word and save it as {target.name}."
        )
    subprocess.run(
        [office, "--headless", "--convert-to", "pdf", "--outdir", str(target.parent), str(word)],
        check=True,
        capture_output=True,
    )
    word.unlink()
    return target
