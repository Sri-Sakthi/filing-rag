# Filing RAG

Extract tables and charts from 10-K filings with detection transformers (DETR), save them as
JSON and CSV, and ask questions about them with page citations.

**[Open the live dashboard](https://sri-sakthi.github.io/filing-rag/)**

The included example uses Microsoft's 10-K reports for fiscal years 2023, 2024 and 2025.

![Extracted income statement](docs/tables.png)

## How it works

```mermaid
flowchart LR
    A[10-K PDF] --> B[Layout detection<br>Deformable DETR]
    B --> C[Table structure<br>Table Transformer]
    B --> D[Figure crop and OCR]
    C --> E[JSON and CSV]
    D --> E
    A --> F[Page text]
    E --> G[Hybrid search<br>BM25 + embeddings]
    F --> G
    G --> H[Ollama or OpenAI]
    H --> I[Answer with page citations]
    E --> J[Trends across years]
```

- **Layout detection** finds tables and figures on each page image.
- **Table structure** predicts rows, columns, headers and spanning cells. Words from the PDF are
  placed into the grid by position, so numbers are copied and not read by a model.
- **Row repair** splits rows that the model merged, using the alignment of the amounts.
- **Search** combines BM25 and `bge-small` embeddings with reciprocal rank fusion. Years named in a
  question decide which reports are searched.
- **Answers** cite pages. Numbers that are not printed in the sources are listed for checking.

### Restated figures

Companies restate earlier years. Microsoft reported 2024 revenue for Productivity and Business
Processes as $77,728 million in its 2024 report and as $106,820 million in its 2025 report, after it
reorganized its segments. Mixing the two gives wrong growth rates. The `trend` command uses the
latest figure, shows the others, and computes growth only within a single report:

```
$ filingrag trend Revenue --section "Productivity and Business Processes"
...
2024     $ 106,820 millions     +13.5%  FY2025 report, page 39
      restated: the FY2024 report shows $ 77,728
      growth is within the FY2025 report
2025     $ 120,810 millions     +13.1%  FY2025 report, page 39
```

## Install

Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[app,dev]"
```

Other programs:

- [Tesseract](https://tesseract-ocr.github.io/) reads charts and scanned pages.
- [LibreOffice](https://www.libreoffice.org/) converts Microsoft's Word files to PDF. It is only
  needed for `filingrag download`.
- [Ollama](https://ollama.com/) runs the local answer model: `ollama pull qwen3:4b-instruct`

On a Mac: `brew install tesseract ollama` and `brew install --cask libreoffice`

## Use

```bash
filingrag download          # the three Microsoft reports, into data/pdf
filingrag extract           # tables, figures and text, into data/extracted
filingrag index             # search index, into data/index

filingrag ask "How did Microsoft's total revenue change from 2023 to 2025?"
filingrag search "Intelligent Cloud operating income 2025"
filingrag trend "Research and development"

streamlit run app.py
```

Extraction takes a few seconds per page on a CPU, so allow 20 to 30 minutes for the three reports.
Use `--pages 39-60` to try a part first. A GPU is used when there is one.

To add another company, put the PDF in `data/pdf` and run
`filingrag extract data/pdf/report.pdf --company Name`, then `filingrag index`.

### Answer model

Ollama is the default. If `OPENAI_API_KEY` is set, OpenAI is used. `--llm ollama` or `--llm openai`
overrides this.

| Variable | Default |
|---|---|
| `FILINGRAG_LLM` | `auto` |
| `FILINGRAG_OLLAMA_MODEL` | `qwen3:4b-instruct` |
| `FILINGRAG_OPENAI_MODEL` | `gpt-6-luna` |
| `FILINGRAG_STRUCTURE_MODEL` | `microsoft/table-transformer-structure-recognition-v1.1-fin` |
| `FILINGRAG_LAYOUT_MODEL` | `Aryn/deformable-detr-DocLayNet` |

With OpenAI, the retrieved passages are sent to its API. With Ollama, nothing leaves your computer.

## Results

### Table structure: FinTabNet.c

1,000 random tables from the test split, with the published pretrained weights.

| Metric | Score |
|---|---|
| GriTS-Con (cell text) | 0.989 |
| GriTS-Top (cell topology) | 0.992 |
| Tables reproduced exactly | 85.2% |
| Numbers in the right row and column, precision / recall | 0.964 / 0.962 |

GriTS is implemented in `src/filingrag/grits.py` from the paper. It is not the authors' code, so
small differences from published scores are possible. On 200 validation tables, row repair raised
GriTS-Con from 0.9873 to 0.9883.

### Detection: DocLayNet

300 random financial report pages from the test split, at IoU 0.5.

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Table | 0.878 | 0.811 | 0.843 |
| Figure | 0.939 | 0.654 | 0.771 |

DocLayNet's financial reports are mostly designed annual reports, which are harder than plain 10-K
pages. In the three Microsoft 10-Ks, 198 of 209 numeric tables (95%) were extracted with at least 80%
of their numbers, compared with the original Word files.

### Question answering: Microsoft 10-Ks

36 questions in `eval/questions.json` on revenue, growth, expenses, profit, segments, balance sheet
and cash flow. The table shows how often the retrieved passages contain all of the needed figures.

| Search | hit@1 | hit@3 | hit@5 | hit@8 |
|---|---|---|---|---|
| BM25 | 22% | 39% | 56% | 64% |
| Dense | 53% | 61% | 69% | 83% |
| Hybrid | 47% | 78% | 83% | 86% |
| Hybrid + year routing | 53% | 83% | 89% | 94% |

With 8 passages and `qwen3:4b-instruct` running locally, 33 of 36 answers contained the gold figures.
The 3 misses: for capital spending and for Intelligent Cloud growth, the right table was not
retrieved, and for dividends paid the model gave the amount declared. On capital spending it answered
with an unrelated figure from the sources, so check answers against the cited page.

The questions were written while building this project, so treat these scores as a check on this
corpus and not as a general benchmark.

### Reproduce

```bash
python scripts/benchmark_fintabnet.py --data FinTabNet.c-Structure --limit 1000
python scripts/benchmark_detection.py --data test-00000-of-00006.parquet --limit 300
python scripts/evaluate_rag.py --llm ollama
```

Each script says at the top where to get its data.

## Fine-tuning

```bash
python scripts/train_structure.py --data FinTabNet.c-Structure --epochs 5 --out models/structure
FILINGRAG_STRUCTURE_MODEL=models/structure filingrag extract
```

Use a GPU. The results above are from the pretrained weights, not from a fine-tuned model.

## Limits

- Charts are cropped and their printed text is read. Values are not estimated from bars or lines.
- Microsoft's 10-Ks contain no charts. Chart extraction was tried on the stock performance graphs in
  the AMD 2022 and Best Buy 2023 reports.
- A table that continues on the next page is saved as two tables.
- Small local models can make arithmetic mistakes. Use `trend` for growth rates.

## Layout

```
src/filingrag/   detection, table structure, export, search, answers, command line
scripts/         benchmarks, evaluation, fine-tuning
eval/            questions with gold figures
results/         benchmark output
docs/            static dashboard for GitHub Pages, data written by scripts/build_site.py
tests/           unit tests
app.py           Streamlit app
```

## Credits

[Table Transformer](https://github.com/microsoft/table-transformer),
[FinTabNet.c](https://huggingface.co/datasets/bsmock/FinTabNet.c),
[DocLayNet](https://huggingface.co/datasets/docling-project/DocLayNet-v1.2),
[Aryn deformable DETR](https://huggingface.co/Aryn/deformable-detr-DocLayNet) and
[BGE](https://huggingface.co/BAAI/bge-small-en-v1.5).

MIT license. The filings belong to their companies and are not included.
