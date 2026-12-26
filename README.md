# Advanced RAG · Academic Research Assistant

Upload research papers, ask questions across them, and trace answers back to PDF filenames and page numbers. The Streamlit app combines keyword and semantic search with a two-stage Gemini workflow that drafts and reviews answers.

> **Privacy** — PDF indexing and search run locally. The app sends your question and retrieved passages to Gemini for drafting and review. Optional Semantic Scholar search also sends your question to Semantic Scholar. Use documents you have permission to share with these services.

## Run locally

You'll need Python 3.11 (the version used for development), Git, a [Gemini API key](https://aistudio.google.com/apikey), and internet access for model downloads and API calls.

### 1. Clone and install

In Windows PowerShell, run these commands from the directory where you want to keep the project.

```powershell
git clone https://github.com/Nish613/advanced_rag.git
cd advanced_rag
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

On macOS or Linux, use `python3 -m venv venv`, activate with `source venv/bin/activate`, and copy the template with `cp .env.example .env`. Only copy the template on first setup to avoid overwriting existing keys.

### 2. Configure the API keys

Open `.env` and replace the Gemini placeholder. Leave the second value empty unless you have a [Semantic Scholar API key](https://www.semanticscholar.org/product/api).

```dotenv
GOOGLE_API_KEY=your_gemini_api_key
SEMANTIC_SCHOLAR_API_KEY=
```

Keep real keys in `.env`. Only the example file belongs in Git.

### 3. Start Streamlit

```powershell
python -m streamlit run app.py
```

Open the local URL printed in the terminal, usually [localhost:8501](http://localhost:8501). The first launch downloads the embedding and reranking models. Qdrant runs locally without Docker.

## Try your first question

1. Upload a text-based PDF, such as [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/pdf/2005.11401). The repository starts with an empty library.
2. Select **Ingest PDFs** and check that the filename appears under **Indexed PDFs**.
3. Leave **Verify with Semantic Scholar** unchecked for your first question.
4. Ask the following question and expand **View retrieved sources** to compare the answer with the passages.

> How do RAG-Sequence and RAG-Token differ in how they use retrieved documents? Explain in simple terms and cite the relevant pages.

## How an answer is produced

| Stage | What happens |
| --- | --- |
| Index PDFs | PyPDF extracts each page. The app splits text into 350-word chunks with 50 words of overlap, embeds them with BGE Small, and stores them in Qdrant. |
| Retrieve | A vector search finds related concepts and BM25 finds keyword matches. Reciprocal Rank Fusion combines the rankings. A MiniLM cross-encoder reranks candidates, and the app selects up to eight passages with preference for coverage across papers. |
| Search externally | When enabled, Semantic Scholar returns up to three paper records. These support bibliographic details. A matching title alone cannot establish a paper's findings. |
| Draft and review | LangGraph calls Gemini 3.5 Flash Lite to draft an answer and review it against the evidence. Pydantic structures the claims and references. |
| Check citations | Python checks source IDs and looks for supporting quotes in the normalized source text. The app attaches filenames and PDF page numbers to accepted claims and flags gaps in coverage. |

Quote matching checks that cited text exists. It cannot guarantee that the text supports every interpretation. Check the original papers before using answers in academic work.

## Manage the knowledge base

The sidebar lists indexed PDFs and chunk counts. The library persists in `qdrant_db/` between runs. BM25 is rebuilt from the stored passages on startup.

- Uploading identical indexed passages again is blocked, even under another filename.
- To replace a paper, remove the previous version first or give the new version a distinct filename.
- **Delete selected PDFs** removes all indexed chunks for the selected filenames. **Clear knowledge base** removes the entire index contents. Both require confirmation. Original PDF files and existing chat messages are preserved.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Zero chunks indexed | Check whether you can select text in the PDF. Image-only scans need OCR before upload. |
| Insufficient evidence | Inspect the retrieved sources, ask about one topic at a time, or add a paper that directly covers the question. |
| Semantic Scholar returns 429 | External search is rate-limited. Leave it off to continue with your PDFs, retry later, or configure a Semantic Scholar key. |
| Gemini returns a quota error | Check the Gemini project's quota and model access. Disabling Semantic Scholar still leaves Gemini in use. |
| Qdrant reports a storage lock | Stop other app processes using the same database before restarting. |

## Project files

| File | Responsibility |
| --- | --- |
| [app.py](app.py) | Streamlit chat, uploads, library management, and source display |
| [rag_engine.py](rag_engine.py) | PDF processing, indexing, hybrid retrieval, reranking, and Semantic Scholar requests |
| [agent_graph.py](agent_graph.py) | LangGraph workflow, Gemini prompts, structured review, and citation checks |
| [requirements.txt](requirements.txt) | Python dependencies |
| [.env.example](.env.example) | Environment variable template |
