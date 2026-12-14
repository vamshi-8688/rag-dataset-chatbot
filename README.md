# RAG-Based Dataset Chatbot

A Retrieval-Augmented Generation chatbot that answers questions using records from a CSV or JSON dataset. It uses Sentence Transformers for embeddings, FAISS for semantic retrieval, OpenAI for answer generation, and Streamlit for the interface.

## Architecture

User question → Sentence Transformer embedding → FAISS top-k search → relevance threshold → OpenAI chat completion with retrieved context → answer and source records.

## Requirements

- Python 3.10 or later
- An OpenAI API key with API access and available billing/credits
- Internet access for installing packages and downloading the embedding model on first run

## Windows setup (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and set your real `OPENAI_API_KEY`. Do not share the key or commit `.env` to GitHub.

## Run

From the project root:

```powershell
streamlit run app.py
```

The app opens in your browser. By default, it uses `data/college_faq.csv`. You can also upload a CSV or JSON dataset in the sidebar.

## Dataset format

CSV example:

```csv
question,answer,category
What courses are available?,B.Tech and MBA,Academics
```

The app turns each non-empty row into one searchable document. For best results, use clear text columns and keep each row focused on one topic.

## Configuration

In `.env`:

```env
OPENAI_API_KEY=your_key
OPENAI_MODEL=gpt-4o-mini
SIMILARITY_THRESHOLD=0.35
TOP_K=3
```

The threshold is a starting point, not a universal value. Similarity distributions vary by dataset. Evaluate factual, paraphrased, and out-of-dataset questions and tune the threshold. A similarity threshold alone cannot guarantee that an LLM answer is factually grounded.

## Tests

```powershell
pytest -q
```

Use `test_report.md` to record at least 10 actual test results. Verify both retrieved records and generated answers.

## Project structure

```text
rag-dataset-chatbot/
├── data/
│   └── college_faq.csv
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── llm.py
│   └── chatbot.py
├── tests/
├── vector_db/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── test_report.md
```

## Important limitations

- The included college FAQ is sample data for demonstrating the pipeline. Replace it with the dataset approved for your assignment.
- The FAISS index and embeddings are built in memory when the app starts; they are not persisted between app restarts.
- Similarity filtering reduces irrelevant retrieval but does not prove answer correctness. Inspect source records and complete the test report before submission.
- OpenAI API usage may incur charges. The API key is separate from a ChatGPT subscription.
