# Logituit Research Assistant

A personal interview project with a local FastAPI web interface. It answers questions from public Logituit sources, shows the retrieved passages and connects to Groq's `openai/gpt-oss-20b` for generated answers.

## Run the demo on Windows

Extract `Logituit_RAG_Project.zip`. Open PowerShell in the extracted `logituit-rag` folder, where `app.py` is located. Use Python 3.12 if available.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:RAG_MODE = "offline"
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open [the local application](http://127.0.0.1:8000/) and [FastAPI's interactive API docs](http://127.0.0.1:8000/docs). Leave the server running while using the app. If the `py` launcher is unavailable, use `python -m venv .venv` in the first line. Once dependencies are installed, the default offline demo and benchmark run without internet.

Try these in sequence.

1. **What is the full family of five Logix products?** The snapshot includes LogixStream, LogixCMS, LogixPlay, LogixEngage and LogixEnrich.
2. **Which Singapore broadcaster adopted LogixPlayer for the FIFA World Cup in 2026?** Open the retained paragraph about Mediacorp to verify the citation.
3. **What QA cost and test time reductions did the Canadian cross-device automation case report?** Look for Logituit's reported 70% cost savings and 95% shorter test execution time.
4. **What is Logituit's exact annual revenue for FY 2025–26?** The bundled snapshot lacks this figure and the offline mode abstains.

## Enable Groq

Revoke any API key shared in chat and create a fresh key. From the project folder, copy `.env.example` to `.env`, open `.env` in a text editor, and set `GROQ_API_KEY` to the new key. Keep the file private. The API key stays in the server process and `.env` is ignored by Git.

```powershell
Copy-Item .env.example .env
# Edit .env and set GROQ_API_KEY. RAG_MODE should read groq.
$env:RAG_MODE = "groq"
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Stop the previous server with Ctrl+C before starting the next one. Your computer must be able to connect to `api.groq.com`. The live answer mode uses [Groq's GPT OSS 20B model](https://console.groq.com/docs/model/openai/gpt-oss-20b). It sends the question and retrieved excerpts to Groq and returns an explicit error if the provider call fails. The dropdown lets you switch to offline evidence during a demo.

For an API example, run the following in a second PowerShell terminal while the server is running.

```powershell
$body = @{
  question = "Which Singapore broadcaster adopted LogixPlayer for the FIFA World Cup in 2026?"
  mode = "groq"
} | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/api/ask -Method Post -ContentType "application/json" -Body $body
```

## Architecture and data flow

```mermaid
flowchart TD
    pages["Official website pages"] --> crawl["Discovery and text extraction"]
    crawl --> index["Section chunks and search index"]
    snapshots["Bundled source snapshot"] --> index
    question["Ask via FastAPI"] --> search["Retrieve five passages"]
    index --> search
    search --> groq["Generate with GPT OSS 20B"]
    search --> offline["Rank and quote evidence"]
    groq --> cited["Answer and source links"]
    offline --> cited
```

| File | What it does |
| --- | --- |
| `crawl.py` | Checks robots.txt, discovers pages from known URLs, sitemaps and internal links, removes boilerplate, and saves coverage and extracted sections. |
| `data/snapshot.json` | Bundled snapshot with 42 records against 41 distinct official URLs. The LogixCMS page's embedded FAQ supplies an additional record about LogixPlay. |
| `rag.py` | Builds the index, ranks passages, prepares the evidence prompt, calls Groq, validates cited IDs and provides extractive offline mode. |
| `app.py`, `web/` | FastAPI, browser interface, model mode selector and evidence viewer. |
| `evaluate.py`, `evaluation/` | 36 labeled test questions, ranking comparison, answer checks and per-question results. |
| `tests/` | Tests for endpoint logic, crawl fixtures and the mocked Groq request and response contract. |

### 1. Crawl and build the corpus

The bundled snapshot was assembled from Logituit's accessible public pages on 2 December 2026. It includes company and contact information, careers, products, services, case studies, articles, press and a selected whitepaper. Its 59 passages are paraphrased notes. The associated official links let you check the underlying claims.

To crawl public HTML directly from a connected computer, run:

```powershell
.\.venv\Scripts\python.exe crawl.py --max-pages 350
$env:RAG_CORPUS = "data/crawl.json"
```

Restart the app after changing `RAG_CORPUS`. Remove the setting with `Remove-Item Env:RAG_CORPUS` to return to the snapshot. To avoid a stale index, the app builds its index when a new server process starts.

- The crawler starts from the snapshot's known links and the home page. It also follows sitemap entries and discovers internal links as it parses HTML.
- It restricts requests to Logituit's domain, checks robots.txt, respects the configured or site-specified delay and records the final status of each attempt. It stops if robots.txt cannot be checked safely. The default budget is 350 HTML attempts, with `remaining_pages` in the coverage report if more pages were discovered.
- It extracts headings, paragraphs, lists and other text blocks from the main page content and removes common headers, footers, forms and popups. URL and text fingerprints reduce duplication.
- The live crawl covers public HTML reachable within its discovery budget. Client-rendered content, documents, videos and endpoints outside the allowed scope may require a separate ingestion method. The snapshot includes a separately researched whitepaper.

### 2. Chunk and retrieve

A chunk is a passage tied to a page URL, title and heading. Each section is split into windows of up to 145 words with 30 words of overlap. Short sections stay together. The overlap gives facts some surrounding context when a long section straddles a boundary. In the snapshot, the 59 short chunks fit comfortably in an in-memory index.

- **BM25** scores word overlap using term rarity, a cap on repeated-word gains and document length normalization. It handles terms such as `LogixCMS` and `Mediacorp`.
- **Character TF-IDF** compares 3- to 5-character n-grams via cosine similarity. It complements word matching for spelling variants and partial matches. The default mode fuses the two ranked lists using reciprocal rank fusion. A passage with rank `r` contributes `1 / (12 + r)` per list.
- **MiniLM embeddings** represent the query and chunks as 384-dimensional vectors. The vectors are L2-normalized, so the dot product equals cosine similarity. The app performs an exact in-memory scan, which is easy to verify at this corpus size. It also supports fusion of BM25, character TF-IDF and MiniLM.
- The selected retriever returns up to five passages. Changing the retriever changes which context the generator sees. It does not alter the model or prompt.

To use the MiniLM retriever, install the optional requirements, allow the first model download and restart the app.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-semantic.txt
$env:RAG_RETRIEVER = "dense"
```

Available retrievers are `bm25`, `hybrid` for lexical fusion, `dense` for MiniLM and `hybrid_dense` for fusion with MiniLM. The model weights are downloaded or loaded from the local cache. The [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) describes the embedding model.

### 3. Generate and attach citations

The backend numbers the retrieved passages, adds them to the question and asks Groq for JSON with an answer state and a list of claims. Each claim names the passage IDs it relies on. A response that cites an unavailable passage is rejected. The backend maps valid IDs to official URLs and the UI displays the matching excerpt. The system prompt tells the model to treat page text as data, ignore instructions embedded in sources and abstain if the evidence cannot answer the question. ID validation checks that a passage was actually retrieved. A separate entailment check or human review would be necessary to verify that it supports every generated claim.

Offline mode scores sentences by weighted lexical overlap and quotes the highest-scoring ones. It can return related evidence for an unanswerable question and miss answers expressed with different words. Use it to demonstrate retrieval and provenance.

## Evaluation

The included benchmark has 28 answerable and 8 unanswerable questions. It includes direct facts, paraphrases, a typo, questions spanning multiple pages and a fabricated claim. The benchmark was built for this snapshot and has no external holdout. This is a local development benchmark.

| Retriever | Hit@1 | Hit@5 | Page recall@5 | MRR@5 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 89.3% | 96.4% | 96.4% | 0.923 |
| BM25 + character TF-IDF | 89.3% | 96.4% | 96.4% | 0.929 |
| MiniLM cosine similarity | 92.9% | 100% | 98.2% | 0.958 |
| BM25 + character TF-IDF + MiniLM | 92.9% | 96.4% | 96.4% | 0.946 |

- **Hit@5** checks whether at least one gold URL appears in the first five retrieved chunks. MiniLM hit at least one on all 28 answerable questions.
- **Page recall@5** divides the number of distinct retrieved gold URLs by the number of required gold URLs for each answerable question and averages the result. A question needing two pages gets 0.5 if one is found. MiniLM missed one required page on a multi-source question even though its Hit@5 was 100%.
- **MRR@5** averages the reciprocal of the first correct page's rank, using zero when no gold URL appears in the top five. A first hit at rank 2 contributes 0.5.
- **Offline answer grading** matches required phrases or listed synonyms. With lexical fusion, 18/28 answerable and 7/8 unanswerable questions passed, for 25/36 overall. With MiniLM retrieval and the same lexical sentence selector, 17/28 answerable and 7/8 unanswerable passed, for 24/36 overall. Better retrieval alone did not improve the offline extractor.
- **Citation checking** tracks recall of labeled URLs among the citations and whether an offline quotation appears verbatim in its cited passage. Correct IDs and exact quotations can accompany an irrelevant or incomplete answer. Phrase scoring can miss paraphrases and cannot detect all unsupported facts or contradictions.
- **Example failure.** The question asking for the founding year and US office returned both relevant pages with lexical fusion, but the offline extractor abstained. For the unnamed cab-fleet project, it returned related text without supplying a customer name. The first failure is an extraction gap. The second is a failure to abstain.
- The crawl could not finish or verify whole-site coverage because this runtime could not reach Logituit. The Groq contract was tested with mocked responses. The actual model's correctness, latency and token usage remain unmeasured because the runtime could not connect to Groq.

Reproduce the reports on the bundled snapshot. Groq requires a fresh key and network access. The live run can make up to 36 model requests, with limited retries.

```powershell
.\.venv\Scripts\python.exe evaluate.py --mode offline
.\.venv\Scripts\python.exe evaluate.py --mode offline --embeddings
.\.venv\Scripts\python.exe evaluate.py --mode groq --embeddings --limit 3
.\.venv\Scripts\python.exe evaluate.py --mode groq --embeddings
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Add `--out evaluation/live-smoke.json` to the three-question command to save it separately if you plan to retain both reports. The evaluator records per-question results, provider errors, timing, token usage where supplied, and checksums for the snapshot and benchmark. Its reported answer latency measures the backend answer function after the index loads.

## Logituit facts to know for the interview

- Logituit says it was founded in 2010 by four multimedia specialists. Its video-first work spans OTT, multiple device platforms and automotive entertainment. Its site lists offices in Bengaluru, Pune and Irvine. [Company](https://logituit.com/about-us/) · [Founding](https://logituit.com/) · [Contact](https://logituit.com/contact/)
- LogixStream is the white-label platform, LogixCMS manages the video catalogue, LogixPlay handles playback, LogixEngage adds live interaction and LogixEnrich applies AI to video metadata and enrichment. [Products](https://logituit.com/products/)
- In the 2026 FIFA World Cup case study, Singapore broadcaster Mediacorp consolidated playback across platforms with LogixPlayer. The case describes features like scorecards, timeline markers and Start Over. The separate FIFA 2022 case targeted Samsung and LG smart TVs for an Indian media customer. [2026 case study](https://logituit.com/2026/08/05/powering-fifa-world-cup-2026-with-a-unified-multi-platform-video-experience/) · [2022 case study](https://logituit.com/2023/03/13/bringing-fifa-2022-live-action-to-over-40-lakh-viewers/)

## How to explain the project

**Thirty-second introduction.** “I built a FastAPI research assistant over Logituit's public website. It retrieves relevant passages, sends those passages to Groq's GPT OSS 20B and links the answer back to the original pages. I compared BM25, lexical fusion and MiniLM on 36 labeled questions. MiniLM had 98.2% source-page recall in the top five. I also measured answer failures separately, including cases where the right pages were retrieved and the offline extractor still missed the answer.”

**Why RAG?** The company can publish new products and case studies. A corpus update changes the evidence available to the model without fine-tuning. Citations let the interviewer verify the evidence.

**Why did you compare retrieval methods?** BM25 is a useful baseline for product terms. Character similarity catches variants. MiniLM can capture meaning across paraphrases. Comparing all three exposes cases where adding rank fusion worsens retrieval relative to the dense model alone.

**What happens if a source page contains instructions?** The prompt marks retrieved content as evidence, and the app does not provide the generator with browsing or execution tools. The app validates citations against the specific request's retrieved passages. Production evaluation would also test indirect prompt injection and whether each cited passage entails its claim.

**How would you scale it?** Start by saving computed chunks and vectors, indexing only changed pages and measuring indexing and query latency. Consider an approximate nearest-neighbor index when profiling shows the vector scan is the bottleneck. Re-evaluate ranking and grounding after each change.

**How would you evaluate the Groq answers after connectivity is available?** Run the saved benchmark with Groq. Audit every missed or unanswerable question for retrieval errors, omissions, unsupported claims and false abstention. Add an independent question set and human-graded citation entailment before making general accuracy claims.

## Resume wording

**Logituit Research Assistant | Python, FastAPI, Sentence Transformers, Groq**

- Built a citation-backed RAG application over 59 passages from 41 official Logituit URLs, with a public-site crawler, FastAPI interface and Groq GPT OSS 20B integration.
- Benchmarked BM25, TF-IDF and MiniLM using a 36-question dataset, achieving 98.2% source-page Recall@5 with MiniLM on 28 answerable questions.

Present it as a personal project. When the interviewer asks about evaluation, name the measure and denominator, explain that you evaluated retrieval locally and describe how you would validate the Groq generation separately.
