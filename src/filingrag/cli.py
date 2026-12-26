"""Command line interface: filingrag <command>."""

import argparse
import sys
from pathlib import Path

MANIFEST, PDFS, EXTRACTED, INDEX = "data/filings.json", "data/pdf", "data/extracted", "data/index"


def cmd_download(args):
    from .download import download, read_manifest

    for entry in read_manifest(args.manifest):
        print(download(entry, args.out))


def cmd_extract(args):
    from .download import read_manifest
    from .extract import Extractor

    known = {}
    if Path(args.manifest).exists():
        known = {entry["file"]: entry for entry in read_manifest(args.manifest)}
    pdfs = [Path(p) for p in args.pdf] or sorted(Path(PDFS).glob("*.pdf"))
    if not pdfs:
        sys.exit(f"No PDFs given and none found in {PDFS}.")
    extractor = Extractor()
    for pdf in pdfs:
        entry = known.get(pdf.name, {})

        def progress(done, total, name=pdf.name):
            print(f"\r{name}: page {done}/{total}", end="", file=sys.stderr, flush=True)

        result = extractor.run(
            pdf,
            Path(args.out) / pdf.stem,
            company=args.company or entry.get("company"),
            fiscal_year=args.year or entry.get("fiscal_year"),
            pages=parse_pages(args.pages),
            progress=progress,
        )
        print(file=sys.stderr)
        charts = sum(f["chart"] for f in result["figures"])
        print(
            f"{pdf.name}: fiscal year {result['fiscal_year']}, {len(result['tables'])} tables, "
            f"{len(result['figures'])} figures ({charts} charts) -> {Path(args.out) / pdf.stem}"
        )


def cmd_index(args):
    from .index import Index

    folders = [p.parent for p in sorted(Path(args.extracted).glob("*/extraction.json"))]
    if not folders:
        sys.exit(f"Nothing extracted in {args.extracted}. Run 'filingrag extract' first.")
    index = Index.build(folders)
    index.save(args.index)
    print(f"Indexed {len(index.chunks)} chunks from {len(folders)} filings -> {args.index}")


def cmd_search(args):
    from .index import Index, heading

    for n, chunk in enumerate(Index.load(args.index).search(args.question, args.k), 1):
        print(f"[{n}] {heading(chunk)}, page {chunk['page']} ({chunk['kind']})")
        print(chunk["text"], end="\n\n")


def cmd_ask(args):
    from .index import Index, heading
    from .qa import ask

    result = ask(Index.load(args.index), args.question, args.k, args.llm)
    print(result["answer"], end="\n\n")
    for n, chunk in enumerate(result["sources"], 1):
        print(f"[{n}] {heading(chunk)}, page {chunk['page']} {chunk['ref']}".rstrip())
    if result["unsupported"]:
        print("\nNot printed in the sources, check these:", ", ".join(result["unsupported"]))


def cmd_trend(args):
    import json

    from .trend import basis_change, trend

    filings = json.loads((Path(args.index) / "index.json").read_text(encoding="utf-8"))["filings"]
    rows = trend(filings, args.item, args.section)
    if not rows:
        sys.exit(f"No line item matches '{args.item}'.")
    section = f" ({rows[0]['section']})" if rows[0]["section"] else ""
    print(f"{rows[0]['label']}{section}")
    for row in rows:
        growth = f"{row['growth']:+.1%}" if row["growth"] is not None else ""
        source = f"FY{row['filing']} report, page {row['page']}"
        print(f"{row['year']}  {row['text']:>12} {row['unit']:<10} {growth:>8}  {source}")
        for filing, text in row["restated"]:
            print(f"      restated: the FY{filing} report shows {text}")
        if row["restated"] or row["growth_filing"] not in (None, row["filing"]):
            print(f"      growth is within the FY{row['growth_filing']} report")
    if basis_change(rows):
        print(f"Restated from {basis_change(rows)} on: do not compare with the years before.")


def parse_pages(text):
    """'1-3,7' -> [1, 2, 3, 7]"""
    if not text:
        return None
    pages = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        pages.extend(range(int(first), int(last or first) + 1))
    return pages


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="filingrag", description="Extract 10-K tables and charts, then ask questions."
    )
    commands = parser.add_subparsers(required=True)

    p = commands.add_parser("download", help="download the filings in the manifest")
    p.add_argument("--manifest", default=MANIFEST)
    p.add_argument("--out", default=PDFS)
    p.set_defaults(run=cmd_download)

    p = commands.add_parser("extract", help="extract tables, charts and text from PDFs")
    p.add_argument("pdf", nargs="*", help=f"PDF files (default: all in {PDFS})")
    p.add_argument("--manifest", default=MANIFEST)
    p.add_argument("--out", default=EXTRACTED)
    p.add_argument("--pages", help="for example 1-3,7")
    p.add_argument("--company")
    p.add_argument("--year", type=int, help="fiscal year (default: read from the cover page)")
    p.set_defaults(run=cmd_extract)

    p = commands.add_parser("index", help="build the search index")
    p.add_argument("--extracted", default=EXTRACTED)
    p.add_argument("--index", default=INDEX)
    p.set_defaults(run=cmd_index)

    p = commands.add_parser("search", help="show matching tables and passages, without an LLM")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--index", default=INDEX)
    p.set_defaults(run=cmd_search)

    p = commands.add_parser("ask", help="answer a question with citations")
    p.add_argument("question")
    p.add_argument("-k", type=int, default=8)
    p.add_argument("--llm", choices=["auto", "ollama", "openai"])
    p.add_argument("--index", default=INDEX)
    p.set_defaults(run=cmd_ask)

    p = commands.add_parser("trend", help="show a line item over the years with growth")
    p.add_argument("item", help="for example 'Total revenue'")
    p.add_argument("--section", help="heading above the item, for example a business segment")
    p.add_argument("--index", default=INDEX)
    p.set_defaults(run=cmd_trend)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (RuntimeError, FileNotFoundError) as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
