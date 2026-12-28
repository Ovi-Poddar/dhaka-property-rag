# Dhaka Property RAG

A bilingual research assistant for people renting a home, buying a flat or plot, or researching building approvals in Dhaka. Ask in Bangla or English, inspect the official passage behind each answer, or use the guided rental checklist before paying or signing.

## Run locally

Use Python 3.10 or later. In PowerShell from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m dhaka_property_rag
```

Open [the offline demo](http://127.0.0.1:8080). Try a suggested question, expand the cited passages, and inspect **Request trace** to see which sources were retrieved and selected.

For OpenAI generation and embeddings on Windows:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[openai]"
.\Start-DhakaPropertyRag.ps1
```

Open [the OpenAI demo](http://127.0.0.1:8081). The Windows launcher prompts for the credential and stores it encrypted outside the repository. It can reuse an encrypted credential from the earlier LightningDocs launcher on the same account. Use `-ReplaceKey` to rotate it. On other platforms, configure `OPENAI_API_KEY` in the process environment and run `python -m dhaka_property_rag --port 8081 --openai-model gpt-5.4-mini --embedding-model text-embedding-3-small`.

## Architecture

```mermaid
flowchart LR
    UI[Web UI] --> HTTP[Local HTTP API]
    HTTP --> Scope[LangGraph scope check]
    Scope -->|In scope| Search[Hybrid retrieval]
    Scope -->|Records or rules missing| Stop[Abstain]
    Search --- BM25[SQLite FTS5 BM25]
    Search --- Vector[OpenAI embeddings and LanceDB]
    Search --> Evidence[Rank fusion, optional reranking, evidence selection]
    Evidence -->|Supported| Answer[Original passages or GPT-5.4 mini]
    Evidence -->|Insufficient evidence| Stop
    Answer --> Sources[Validated citation links per answer point]
```

- **Corpus.** The package bundles 23 selected legal passages, their official links, and bilingual retrieval notes. Each passage has an edition and provision locator. Citations point to the original text and to a PDF page where available.
- **Retrieval.** SQLite FTS5 provides BM25. OpenAI mode embeds the official passages with `text-embedding-3-small` and stores the vectors in embedded LanceDB. The offline baseline uses local latent semantic vectors. Hybrid mode combines the two rankings with reciprocal rank fusion. Optional reranking weighs provision matches and term overlap.
- **Answering.** The LangGraph scope check handles requests that need property records or rules outside the corpus. The evidence check selects retrieved passages using provision numbers, paired bilingual topic cues, and term overlap. Offline mode shows original passages. OpenAI mode returns structured points, and the server validates each point's citation IDs against the evidence supplied to the model.
- **Operations.** LanceDB reuses a table when the source text and embedding model match. The default runtime folder is `.dhaka-rag/`, configurable with `DHAKA_RAG_STATE_DIR`. Traces record stage timings, sources, decisions, and available token counts. The HTTP server runs on loopback. A public deployment would need authentication, rate limiting, and a deployment-grade server.

## Project layout

| Path | Responsibility |
|---|---|
| `src/dhaka_property_rag/server.py` and `web/` | HTTP routes and the interface |
| `workflow.py` | LangGraph orchestration and request traces |
| `retrieval.py`, `embeddings.py`, and `text.py` | BM25, dense search, normalization, fusion, and reranking |
| `evidence.py` and `providers.py` | Scope checks, evidence selection, generation, and citation validation |
| `data/` | Corpus, source catalog, rental checklist, and evaluation cases |
| `benchmarks/` | Baseline and current offline evaluation reports |
| `scripts/extract_developer_statute.py` | Rebuild selected passages from the official English statute PDF |

## Evaluation

```powershell
.\.venv\Scripts\python.exe -m dhaka_property_rag.evaluate --split development --check
.\.venv\Scripts\python.exe -m dhaka_property_rag.evaluate --split challenge --check
.\.venv\Scripts\python.exe -m dhaka_property_rag.evaluate --split scenarios --check
```

GitHub Actions runs the same checks without an API key. All 33 cases in the development and challenge sets pass across the four offline retrieval modes. The separate 16-case scenario set produced these hybrid results:

| Scenario check | Single-excerpt baseline | Current answer selection |
|---|---:|---:|
| Retrieved every expected passage in the top five | 11/11 | 11/11 |
| Returned every expected fact and citation | 2/11 | 11/11 |
| Declined requests outside the active evidence | 5/5 | 5/5 |

The scenarios guided development. These scores measure curated regression coverage, and the labels have no independent legal review. Two live questions verified that English and Bangla multi-part answers attach the expected source to each point. [Baseline](benchmarks/scenarios-baseline.json) · [Current scenarios](benchmarks/scenarios.json)

## Sources and scope

The corpus covers developer sales, advance rent and receipts, lease and sale-contract registration, selected building approvals, and a provision on access by necessity. Individual title, exact fees, plot-specific compliance, and dispute outcomes require additional records or authorities.

- [Real Estate Development and Management Act 2010, official English edition](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-legislativediv/2024/12/e9a5efff93b24a12bb294eb9486676b7.pdf)
- [Dhaka Metropolitan Building Rules 2025 gazette](https://www.dpp.gov.bd/upload_file/gazettes/59524_18991.pdf)
- [Registration Act, consolidated Section 17A](https://bdlaws.minlaw.gov.bd/act-90/section-22918.html?lang=bn)
- [Bangladesh Premises Rent Control Act 1991](https://bdlaws.minlaw.gov.bd/act-print-748.html)

When updating the corpus, verify the provision, edition and effective date, add the original passage with its locator, and rerun the offline checks. To regenerate the developer-law excerpts, install `.[ingest]` and pass a local copy of the linked English PDF to `scripts/extract_developer_statute.py`.
