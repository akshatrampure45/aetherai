# AetherAI
AI search, research and agent platform: chat, web search, your own files (PDF, DOCX, TXT, CSV, Excel, images), charts, memory and answer-quality checks.

## Run on Windows (type these in a VS Code terminal opened in this folder)
1. python -m venv venv
2. venv\Scripts\python -m pip install -r requirements.txt
3. Copy .env.example to .env and add your Groq key and Hugging Face token
4. venv\Scripts\python run.py
5. Open http://127.0.0.1:8000  (status page: /api/stack, quality stats: /api/eval, metrics: /metrics)

If Windows blocks .bat files or a library (spaCy), use the commands above. The app falls back automatically.

## Stack
FastAPI, SQLite, JWT, LangChain (splitter, prompts), LangGraph (agent graph), NLTK, spaCy (optional), Hugging Face embeddings,
Groq models (answers + vision), pandas/NumPy/Plotly, optional Tavily/Brave/Firecrawl, optional Redis, Docker, GitHub Actions CI, Prometheus.

## Not included
PostgreSQL (uses SQLite), DuckDB, Ragas/DeepEval (a lightweight quality check is built in).
