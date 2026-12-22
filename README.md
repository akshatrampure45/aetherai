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
| Layer | Technology |
|---|---|
| Language | Python |
| Backend | FastAPI, Uvicorn, Pydantic |
| Database | SQLite |
| Authentication | JWT |
| Frontend | HTML, CSS, JavaScript, Plotly.js |
| AI frameworks | LangChain, LangGraph, NLTK |
| Data processing | pandas, NumPy |
| File handling | pypdf, python-docx, openpyxl |
| Language and vision models | Groq |
| Image creation | Pollinations |

# Features
Chat with saved conversations. Every chat keeps its own history in the sidebar.
Web search with source cards, a reliability rating and a grounding score.
File upload for PDF, Word, text, spreadsheet and image files. Images are read by a vision model.
Data analysis that calculates statistics with pandas and draws bar, line, scatter and histogram charts with Plotly.
Image creation from a text description.
Secure sign in with a private account for every user.
A clean dark interface with live streaming answers.


