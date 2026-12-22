import os, re, json, math, time, sqlite3, hashlib, secrets, html
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, quote
from concurrent.futures import ThreadPoolExecutor
import httpx, jwt, numpy as np, pandas as pd
from fastapi import FastAPI, UploadFile, File, Depends, HTTPException, Header
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"; (DATA / "documents").mkdir(parents=True, exist_ok=True); (DATA / "datasets").mkdir(exist_ok=True)
envf = ROOT / ".env"
if envf.exists():
    for l in envf.read_text().splitlines():
        if "=" in l and not l.startswith("#"):
            k, v = l.split("=", 1); os.environ.setdefault(k.strip(), v.strip())
sf = DATA / ".secret"
if not sf.exists(): sf.write_text(secrets.token_hex(32))
SECRET = os.getenv("SECRET_KEY", "change-me")
if SECRET == "change-me": SECRET = sf.read_text()

def db(sql, args=(), one=False):
    c = sqlite3.connect(DATA / "aether.db"); c.row_factory = sqlite3.Row
    cur = c.execute(sql, args); rows = cur.fetchall(); c.commit(); last = cur.lastrowid; c.close()
    if sql.strip().lower().startswith("select"): return (rows[0] if rows else None) if one else rows
    return last
for s in ["create table if not exists users(id integer primary key, email text unique, pw text, salt text)",
          "create table if not exists docs(id integer primary key, user_id int, name text, kind text, text text)",
          "create table if not exists chunks(id integer primary key, doc_id int, user_id int, text text)",
          "create table if not exists msgs(id integer primary key, user_id int, role text, content text)"]: db(s)


# ---------- optional AI libraries (each falls back safely if missing or blocked by Windows) ----------
STACK = {}
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_core.prompts import PromptTemplate
    SRC_PROMPT = PromptTemplate.from_template("Sources:\n{ctx}\n\n{ask}"); STACK["langchain"] = True
except Exception: STACK["langchain"] = False
try:
    import nltk
    from nltk.tokenize import RegexpTokenizer
    from nltk.sentiment import SentimentIntensityAnalyzer
    from nltk.corpus import stopwords
    for _p in ("vader_lexicon", "stopwords"): nltk.download(_p, quiet=True)
    SIA = SentimentIntensityAnalyzer(); NSTOP = set(stopwords.words("english")); TOKZ = RegexpTokenizer(r"[A-Za-z']{3,}"); STACK["nltk"] = True
except Exception: STACK["nltk"] = False
NLP = None
try:
    import spacy
    NLP = spacy.load("en_core_web_sm"); STACK["spacy"] = True
except Exception: STACK["spacy"] = False
HF_URL = "https://router.huggingface.co/hf-inference/models/sentence-transformers/all-MiniLM-L6-v2/pipeline/feature-extraction"
def embed(texts):
    tk = os.getenv("HF_TOKEN")
    if not tk: return None
    try:
        r = httpx.post(HF_URL, headers={"Authorization": "Bearer " + tk}, json={"inputs": texts, "options": {"wait_for_model": True}}, timeout=60)
        v = r.json(); return v if r.status_code == 200 and isinstance(v, list) and len(v) == len(texts) else None
    except Exception: return None
STACK["huggingface"] = bool(os.getenv("HF_TOKEN"))
try: db("alter table chunks add column emb text")
except Exception: pass

app = FastAPI(title="AetherAI")
def hp(pw, salt): return hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), 100000).hex()
def tok(uid): return jwt.encode({"sub": str(uid), "exp": time.time() + 7 * 86400}, SECRET, "HS256")
def user(authorization: str = Header("")):
    try: return int(jwt.decode(authorization.replace("Bearer ", ""), SECRET, ["HS256"])["sub"])
    except Exception: raise HTTPException(401, "Please sign in again")

class Cred(BaseModel): email: str; password: str
class Ask(BaseModel): question: str; mode: str = "auto"; dataset: int | None = None; conv: int | None = None
class Txt(BaseModel): text: str

@app.post("/api/register")
def register(c: Cred):
    if len(c.password) < 6: raise HTTPException(400, "Password must be at least 6 characters")
    salt = secrets.token_hex(16)
    try: uid = db("insert into users(email,pw,salt) values(?,?,?)", (c.email.lower(), hp(c.password, salt), salt))
    except sqlite3.IntegrityError: raise HTTPException(400, "Email already registered")
    return {"token": tok(uid)}

@app.post("/api/login")
def login(c: Cred):
    u = db("select * from users where email=?", (c.email.lower(),), one=True)
    if not u or hp(c.password, u["salt"]) != u["pw"]: raise HTTPException(401, "Wrong email or password")
    return {"token": tok(u["id"])}

# ---------- documents / ingestion ----------
IMG = (".png", ".jpg", ".jpeg", ".webp", ".gif")
TXT = (".txt", ".md", ".json", ".log", ".py", ".js", ".html", ".xml", ".yaml", ".yml")
def describe_image(raw, name):
    import base64, mimetypes
    if len(raw) > 3_000_000: raise HTTPException(400, "Image is too large (max about 3 MB)")
    base = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
    body = {"model": os.getenv("VISION_MODEL", "qwen/qwen3.8-27b"), "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Describe this image in detail. Transcribe all visible text exactly. For charts, tables or diagrams, explain what they show, including the numbers."},
        {"type": "image_url", "image_url": {"url": f"data:{mimetypes.guess_type(name)[0] or 'image/png'};base64," + base64.b64encode(raw).decode()}}]}]}
    if "groq" in base: body["reasoning_format"] = "hidden"
    try:
        r = httpx.post(base + "/chat/completions", headers={"Authorization": "Bearer " + os.getenv("LLM_API_KEY", "")}, json=body, timeout=120)
        r.raise_for_status(); return r.json()["choices"][0]["message"]["content"] or ""
    except Exception as e: raise HTTPException(400, "Could not read this image with the vision model: " + str(e)[:160])

def extract(name, raw):
    n = name.lower()
    if n.endswith(".pdf"):
        import pypdf, io
        return "\n".join((p.extract_text() or "") for p in pypdf.PdfReader(io.BytesIO(raw)).pages)
    if n.endswith(".docx"):
        import docx, io
        return "\n".join(p.text for p in docx.Document(io.BytesIO(raw)).paragraphs)
    if not n.endswith(TXT): raise HTTPException(400, "Unsupported file type. Use PDF, DOCX, TXT, MD, CSV, Excel or an image (PNG, JPG, WEBP).")
    return raw.decode("utf-8", "ignore")

def chunk(text, size=180, overlap=30):
    if STACK.get("langchain"):
        return [c for c in RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120).split_text(text) if len(c) > 30]
    w = re.sub(r"\s+", " ", text).split(); out = []
    for i in range(0, max(len(w), 1), size - overlap):
        part = " ".join(w[i:i + size])
        if len(part) > 30: out.append(part)
    return out

@app.post("/api/upload")
async def upload(file: UploadFile = File(...), u: int = Depends(user)):
    raw = await file.read(); name = Path(file.filename).name; n = name.lower()
    if n.endswith((".csv", ".xlsx", ".xls")):
        p = DATA / "datasets" / f"{u}_{int(time.time())}_{name}"; p.write_bytes(raw)
        did = db("insert into docs(user_id,name,kind,text) values(?,?,?,?)", (u, name, "dataset", str(p)))
        return {"id": did, "kind": "dataset"}
    text = describe_image(raw, name) if n.endswith(IMG) else extract(name, raw)
    if not text.strip(): raise HTTPException(400, "No readable text in this file")
    did = db("insert into docs(user_id,name,kind,text) values(?,?,?,?)", (u, name, "document", text[:200000]))
    cs = chunk(text); embs = []
    for i in range(0, len(cs), 32): embs += embed(cs[i:i + 32]) or [None] * len(cs[i:i + 32])
    for c, e in zip(cs, embs): db("insert into chunks(doc_id,user_id,text,emb) values(?,?,?,?)", (did, u, c, json.dumps(e) if e else None))
    return {"id": did, "kind": "document"}

@app.get("/api/docs")
def docs(u: int = Depends(user)):
    return [{"id": r["id"], "name": r["name"], "kind": r["kind"]} for r in db("select id,name,kind from docs where user_id=? order by id desc", (u,))]

@app.delete("/api/docs/{did}")
def rm(did: int, u: int = Depends(user)):
    db("delete from chunks where doc_id=? and user_id=?", (did, u)); db("delete from docs where id=? and user_id=?", (did, u)); return {"ok": True}

# ---------- retrieval ----------
def rag(u, q, k=8):
    rows = db("select c.text, c.emb, d.name from chunks c join docs d on d.id=c.doc_id where c.user_id=?", (u,))
    if not rows: return []
    tk = lambda t: [w for w in re.findall(r"[a-z0-9]{3,}", t.lower()) if w not in STOP]
    toks = [tk(r["text"]) for r in rows]; N = len(rows)
    dfc = Counter(w for t in toks for w in set(t)); qt = set(tk(q)); raw = []
    for t in toks:  # TF-IDF relevance
        tf = Counter(t)
        raw.append(sum((1 + math.log(tf[w])) * math.log(1 + N / dfc[w]) for w in qt if tf[w]) / (len(t) ** 0.5 + 1))
    mx = max(raw) or 1
    qe = embed([q]) if any(r["emb"] for r in rows) else None; qv = np.array(qe[0]) if qe else None
    res = []
    for i, r in enumerate(rows):  # hybrid: embeddings (semantic) + TF-IDF + keyword overlap
        kw = len(qt & set(toks[i])) / max(len(qt), 1); tf_s = raw[i] / mx
        if qv is not None and r["emb"]:
            v = np.array(json.loads(r["emb"])); cos = float(v @ qv / (np.linalg.norm(v) * np.linalg.norm(qv) + 1e-9)); sc = 0.5 * cos + 0.3 * tf_s + 0.2 * kw
        else: sc = 0.7 * tf_s * (0.3 + kw) + 0.3 * kw
        res.append({"text": r["text"], "doc": r["name"], "score": round(sc, 3)})
    res = sorted(res, key=lambda x: -x["score"])[:12]; out = []
    for x in res:  # rerank step: drop near-duplicate passages, keep the best k
        if all(len(set(x["text"].lower().split()) & set(y["text"].lower().split())) / max(len(set(x["text"].lower().split())), 1) < 0.8 for y in out): out.append(x)
    return [x for x in out[:k] if x["score"] > 0.05]

DDG_OFF = 0
def ddg(q, n=5):
    global DDG_OFF
    if time.time() < DDG_OFF: return []
    out = []
    try:
        h = httpx.get("https://html.duckduckgo.com/html/", params={"q": q}, headers={"User-Agent": "Mozilla/5.0"}, timeout=4).text
        cl = lambda t: html.unescape(re.sub(r"<.*?>", "", t)).strip()
        for m in re.finditer(r'class="result__a" href="([^"]+)"[^>]*>(.*?)</a>.*?class="result__snippet"[^>]*>(.*?)</a>', h, re.S):
            url = m.group(1)
            if "uddg=" in url: url = unquote(url.split("uddg=")[1].split("&")[0])
            out.append({"text": cl(m.group(3)), "doc": cl(m.group(2)), "url": url, "score": 0.5})
            if len(out) >= n: break
    except Exception: pass
    if not out: DDG_OFF = time.time() + 600
    return out

def wiki(q, n=5):
    try:
        r = httpx.get("https://en.wikipedia.org/w/api.php", params={"action": "query", "list": "search", "srsearch": q, "format": "json", "srlimit": n},
                      headers={"User-Agent": "AetherAI/1.0 (student project; contact: akshat.dev@gmail.com) httpx"}, timeout=15).json()
        return [{"text": html.unescape(re.sub(r"<.*?>", "", x["snippet"])), "doc": "Wikipedia: " + x["title"],
                 "url": "https://en.wikipedia.org/wiki/" + x["title"].replace(" ", "_"), "score": 0.5} for x in r["query"]["search"]]
    except Exception: return []

_C = {}
try:
    import redis as _redis
    RD = _redis.Redis.from_url(os.environ["REDIS_URL"], socket_timeout=1) if os.getenv("REDIS_URL") else None
except Exception: RD = None
STACK["redis"] = RD is not None
def cache_get(k):
    ks = json.dumps(k)
    try:
        if RD:
            v = RD.get(ks)
            if v: return json.loads(v)
    except Exception: pass
    e = _C.get(ks); return e[1] if e and e[0] > time.time() else None
def cache_set(k, v, ttl=3600):
    ks = json.dumps(k)
    try:
        if RD: RD.setex(ks, ttl, json.dumps(v))
    except Exception: pass
    _C[ks] = (time.time() + ttl, v)

def tavily(q, n=5):
    k = os.getenv("TAVILY_API_KEY")
    if not k: return []
    try:
        r = httpx.post("https://api.tavily.com/search", headers={"Authorization": "Bearer " + k}, json={"query": q, "max_results": n}, timeout=10).json()
        return [{"text": x.get("content", ""), "doc": x.get("title", ""), "url": x.get("url", ""), "score": 0.5} for x in r.get("results", [])]
    except Exception: return []

def brave(q, n=5):
    k = os.getenv("BRAVE_API_KEY")
    if not k: return []
    try:
        r = httpx.get("https://api.search.brave.com/res/v1/web/search", params={"q": q, "count": n}, headers={"X-Subscription-Token": k, "Accept": "application/json"}, timeout=10).json()
        cl = lambda t: html.unescape(re.sub(r"<.*?>", "", t or ""))
        return [{"text": cl(x.get("description")), "doc": cl(x.get("title")), "url": x.get("url", ""), "score": 0.5} for x in r.get("web", {}).get("results", [])]
    except Exception: return []

def read_page(url):
    try:
        if os.getenv("FIRECRAWL_API_KEY"):
            r = httpx.post("https://api.firecrawl.dev/v1/scrape", headers={"Authorization": "Bearer " + os.environ["FIRECRAWL_API_KEY"]}, json={"url": url, "formats": ["markdown"], "onlyMainContent": True}, timeout=20).json()
            return (r["data"]["markdown"] or "")[:2500]
        t = httpx.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=6, follow_redirects=True).text
        t = re.sub(r"(?is)<(script|style|nav|footer|header).*?</\1>", " ", t)
        return re.sub(r"\s+", " ", html.unescape(re.sub(r"<.*?>", " ", t)))[:2500]
    except Exception: return ""

def web(q, n=5):
    key = ["web", q, n]; hit = cache_get(key)
    if hit is not None: return hit
    r = tavily(q, n) or brave(q, n) or ddg(q, n) or wiki(re.sub(r"^(what is|what are|who is|tell me about|explain)\s+", "", q.lower()), n)
    qt = set(re.findall(r"[a-z0-9]{3,}", q.lower())) - STOP
    for x in r:  # score = how many question words the source actually contains
        x["score"] = round(len(qt & set(re.findall(r"[a-z0-9]{3,}", (x["doc"] + " " + x["text"]).lower()))) / len(qt), 2) if qt else 0.2
    if r: cache_set(key, r)
    return r

def models(): return [os.getenv("LLM_MODEL", "llama3.2")] + [m.strip() for m in os.getenv("LLM_FALLBACK_MODELS", "openai/gpt-oss-20b").split(",") if m.strip()]
def _hdr(): return {"Authorization": "Bearer " + os.getenv("LLM_API_KEY", "ollama")}
def _base(): return os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
def _post(body):  # tries the main model, then each fallback model
    for m in models():
        try:
            r = httpx.post(_base() + "/chat/completions", headers=_hdr(), json={**body, "model": m}, timeout=120); r.raise_for_status()
            return r.json()["choices"][0]["message"]
        except Exception: continue
    return None
def llm(prompt, system="You are AetherAI, a precise research assistant. Use only the given sources and cite them as [1], [2].", hist=None):
    m = _post({"messages": [{"role": "system", "content": system}, *(hist or []), {"role": "user", "content": prompt}]})
    return m.get("content") if m else None

# ---------- agents ----------
def research_agent(q):
    with ThreadPoolExecutor(3) as ex: groups = list(ex.map(lambda x: web(x, 4), [q, q + " overview", q + " latest developments"]))
    seen, src = set(), []
    for g in groups:
        for r in g:
            if r["url"] not in seen: seen.add(r["url"]); src.append(r)
    src = src[:8]
    with ThreadPoolExecutor(3) as ex: pages = list(ex.map(lambda x: read_page(x["url"]) if x.get("url", "").startswith("http") else "", src[:3]))
    for x, p in zip(src, pages):
        if len(p) > 300: x["text"] = p[:1200]  # deeper content from the top pages
    return src

def rag_agent(u, q): return rag(u, q)

def data_agent(u, q, did):
    d = db("select * from docs where id=? and user_id=? and kind='dataset'", (did, u), one=True)
    if not d: raise HTTPException(404, "Select a dataset first")
    p = d["text"]; df = pd.read_csv(p) if p.endswith(".csv") else pd.read_excel(p)
    info = f"Columns: {list(df.columns)}\nRows: {len(df)}\nFirst rows:\n{df.head(5).to_string()}\nStats:\n{df.describe(include='all').to_string()[:3000]}"
    a = llm(f"Dataset summary:\n{info}\n\nQuestion: {q}", "You are a data analyst. Answer using only the summary.")
    return a or "No LLM connected, so here is the raw dataset summary:\n\n" + info, [{"doc": d["name"], "text": info[:300], "score": 1.0}]

def verify_agent(src):
    if not src: return {"level": "Low", "score": 0}
    s = sum(x["score"] for x in src) / len(src)
    return {"level": "High" if s > .3 and len(src) >= 3 else "Medium" if s > .12 else "Low", "score": round(s, 2)}

def report_agent(q, src, hist, report=False):
    ctx = "\n\n".join(f"[{i+1}] ({s['doc']}) {s['text']}" for i, s in enumerate(src))
    ask = (f"Write a structured research report (Summary, Key Findings, Details, Conclusion) on: {q}" if report else f"Question: {q}")
    if not src:
        a = llm(q, "Start your reply with: Note - no sources found, answering from general knowledge. Never invent citations or references.", hist)
        return a or "No sources found and no LLM connected."
    a = llm(f"Sources:\n{ctx}\n\n{ask}", hist=hist)
    return a or "No LLM connected (see README to enable one). Most relevant passages:\n\n" + "\n\n".join(f"[{i+1}] {s['text']}" for i, s in enumerate(src[:3]))

DATA_WORDS = {"average", "mean", "sum", "total", "column", "dataset", "csv", "rows", "max", "min", "correlation", "median"}

@app.post("/api/ask")
def ask(b: Ask, u: int = Depends(user)):
    q, mode = b.question.strip(), b.mode
    if mode == "auto" and re.fullmatch(r"(hi+|hello+|hey+|yo|hola|namaste|thanks|thank you|ok|okay|good (morning|afternoon|evening)|how are you)[!. ?]*", q.lower()):
        a = llm(q, "You are AetherAI, a friendly research assistant. Reply in one short sentence and invite a question.") or "Hi! Ask me anything, or upload a file and ask about it."
        db("insert into msgs(user_id,role,content) values(?,?,?)", (u, "user", q)); db("insert into msgs(user_id,role,content) values(?,?,?)", (u, "assistant", a))
        return {"answer": a, "sources": [], "mode": "chat", "reliability": {"level": "High", "score": 1}}
    if mode == "auto":  # orchestrator agent
        has_ds = db("select 1 from docs where user_id=? and kind='dataset'", (u,), one=True)
        mode = "data" if has_ds and b.dataset and DATA_WORDS & set(q.lower().split()) else "docs" if db("select 1 from chunks where user_id=?", (u,), one=True) else "web"
    hist = [{"role": r["role"], "content": r["content"]} for r in reversed(db("select role,content from msgs where user_id=? order by id desc limit 4", (u,)))]
    if mode == "data": ans, src = data_agent(u, q, b.dataset)
    else:
        src = rag_agent(u, q) if mode == "docs" else []
        if mode in ("web", "research") or (mode == "docs" and len(src) < 2): src = src + (research_agent(q) if mode != "web" else web(q, 6))
        ans = report_agent(q, src, hist, mode == "research")
    v = verify_agent(src)
    db("insert into msgs(user_id,role,content) values(?,?,?)", (u, "user", q)); db("insert into msgs(user_id,role,content) values(?,?,?)", (u, "assistant", ans))
    return {"answer": ans, "sources": src, "mode": mode, "reliability": v}

@app.get("/api/history")
def history(u: int = Depends(user)):
    return [{"role": r["role"], "content": r["content"]} for r in db("select role,content from msgs where user_id=? order by id", (u,))]

@app.delete("/api/history")
def clear(u: int = Depends(user)): db("delete from msgs where user_id=?", (u,)); return {"ok": True}

# ---------- NLP ----------
STOP = set("the and for that with this from are was were have has had not but you your can will would there their they them its our out all any one into than then also been more most such over about which what when where who how".split())
POS = set("good great excellent love best amazing happy positive success improved strong".split()); NEG = set("bad poor terrible hate worst sad negative fail failure problem weak".split())
@app.post("/api/nlp")
def nlp(b: Txt, u: int = Depends(user)):
    t = b.text
    w = TOKZ.tokenize(t.lower()) if STACK["nltk"] else re.findall(r"[a-zA-Z']{3,}", t.lower())
    sw = (NSTOP | STOP) if STACK["nltk"] else STOP
    kw = [k for k, _ in Counter(x for x in w if x not in sw).most_common(10)]
    ents = sorted({e.text for e in NLP(t[:20000]).ents})[:20] if NLP else sorted(set(re.findall(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\b", t)))[:20]
    if STACK["nltk"]: c = SIA.polarity_scores(t)["compound"]; sent = "positive" if c > .05 else "negative" if c < -.05 else "neutral"
    else: sc = sum(x in POS for x in w) - sum(x in NEG for x in w); sent = "positive" if sc > 0 else "negative" if sc < 0 else "neutral"
    return {"keywords": kw, "entities": ents, "sentiment": sent}



# ---------- upgrades: tools, LangGraph, advanced RAG, memory, evaluation, metrics ----------
import ast, operator as op, threading
from typing import Any, TypedDict
try:
    from langgraph.graph import StateGraph, START, END
    STACK["langgraph"] = True
except Exception: STACK["langgraph"] = False
for _s in ["create table if not exists facts(id integer primary key, user_id int, fact text)",
           "create table if not exists mem(user_id integer primary key, summary text, upto int)",
           "create table if not exists evals(id integer primary key, user_id int, mode text, grounded real, cites_ok int, first_s real, total_s real)",
           "create table if not exists convs(id integer primary key, user_id int, title text)",
           "create table if not exists mem2(conv_id integer primary key, summary text, upto int)"]: db(_s)
try: db("alter table msgs add column conv_id int")
except Exception: pass

MET = {"requests": 0, "errors": 0, "sec": 0.0}
@app.middleware("http")
async def metrics_mw(request, call_next):
    t = time.time(); MET["requests"] += 1
    try: resp = await call_next(request)
    except Exception: MET["errors"] += 1; raise
    MET["sec"] += time.time() - t; return resp
@app.get("/metrics")
def metrics():
    from fastapi.responses import PlainTextResponse
    return PlainTextResponse(f"aetherai_requests_total {MET['requests']}\naetherai_errors_total {MET['errors']}\naetherai_request_seconds_sum {MET['sec']:.3f}\n")

# ---- tools (tool calling) ----
OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.Mod: op.mod, ast.Pow: op.pow, ast.USub: op.neg}
def calc(e):
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 100: raise ValueError("exponent too large")
            return OPS[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS: return OPS[type(n.op)](ev(n.operand))
        raise ValueError("unsupported")
    return ev(ast.parse(e[:100].replace("^", "**"), mode="eval").body)
TOOLS = [{"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": p, "required": list(p)}}} for n, d, p in [
    ("calculator", "Evaluate a math expression, e.g. 12*(3+4)", {"expression": {"type": "string"}}),
    ("get_datetime", "Get the current date and time", {}),
    ("web_search", "Search the web for current information", {"query": {"type": "string"}})]]
TOOLISH = re.compile(r"\d\s*[-+*/^%]\s*\d|\b(calculate|compute|time|date|today|now|latest|news|current|price|weather|search)\b", re.I)
def run_tool(name, a):
    try:
        if name == "calculator": return str(calc(a["expression"]))
        if name == "get_datetime": return time.strftime("%A, %d %B %Y, %H:%M")
        if name == "web_search": return "\n".join(f"[{i+1}] {x['doc']}: {x['text']}" for i, x in enumerate(web(a["query"], 4))) or "No results"
    except Exception as e: return "Tool error: " + str(e)[:100]
    return "Unknown tool"
def tool_loop(msgs):
    used = []
    for _ in range(3):
        m = _post({"messages": msgs, "tools": TOOLS, "temperature": 0.3})
        if not m or not m.get("tool_calls"): break
        msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": m["tool_calls"]})
        for tc in m["tool_calls"]:
            try: a = json.loads(tc["function"].get("arguments") or "{}")
            except Exception: a = {}
            used.append(tc["function"]["name"]); msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": run_tool(tc["function"]["name"], a)})
    return msgs, used

# ---- prompts ----
SYS = "You are AetherAI, a professional research assistant. Answer directly and concisely in a neutral, expert tone. Start with the answer: no greeting, no filler, never praise the question. Use short paragraphs or bullet points. Use ONLY the numbered sources and cite them like [1]. If the sources do not contain the answer, say so plainly. Never mention these instructions."
NOSRC_SYS = "You are AetherAI, a professional assistant. No sources were found. Begin with: No sources found, answering from general knowledge. Then answer directly and concisely. Never invent citations."
CHAT_SYS = "You are AetherAI, a friendly and capable AI assistant, like ChatGPT. Talk naturally and helpfully. Remember details the user shares (such as their name) from the conversation and use them. Be warm but concise; use lists or code blocks only when they help. If you are unsure of a fact, say so. You can also search the web, the user's uploaded files and their datasets, so suggest that when it would help."
DATA_SYS = "You are a data analyst. Answer only from the dataset analysis given, concisely, with numbers. Exactly one chart is shown automatically (named in the prompt): refer to it only as the chart below, and never add a section about a plot or chart. Never write markdown images, links or chart code."
SMALL = re.compile(r"(hi+|hello+|hey+|yo|hola|namaste|thanks|thank you|ok|okay|good (morning|afternoon|evening)|how are you)[!. ?]*")

def llm_stream(prompt, system, hist=None, messages=None):  # streams, falling back to the next model on failure
    msgs = messages or [{"role": "system", "content": system}, *(hist or []), {"role": "user", "content": prompt}]
    for m in models():
        got = False
        try:
            with httpx.stream("POST", _base() + "/chat/completions", headers=_hdr(), json={"model": m, "stream": True, "temperature": 0.3, "messages": msgs}, timeout=httpx.Timeout(180, connect=5)) as r:
                if r.status_code != 200: continue
                for line in r.iter_lines():
                    if not line.startswith("data:"): continue
                    d = line[5:].strip()
                    if d == "[DONE]": break
                    try: t = json.loads(d)["choices"][0]["delta"].get("content")
                    except Exception: continue
                    if t: got = True; yield t
        except Exception: pass
        if got: return

# ---- advanced RAG: query rewriting + LLM reranking ----
def rewrite(u, q, conv=None):
    h = [{"role": r["role"], "content": r["content"][:300]} for r in reversed(db("select role,content from msgs where user_id=? and conv_id=? order by id desc limit 4", (u, conv)))]
    if not h or (len(q.split()) > 7 and not re.search(r"\b(it|this|that|they|them|those|these|he|she|its)\b", q.lower())): return q
    a = llm(q, "Rewrite the user's latest message as a standalone search query, resolving pronouns using the conversation. Output only the query.", h)
    return (a or q).strip().strip('"')[:200] or q
def rerank(q, c, k=5):
    if len(c) <= k: return c
    a = llm("Question: " + q + "\n\n" + "\n".join(f"{i}. {x['text'][:200]}" for i, x in enumerate(c)), f"Rank the passages by relevance to the question. Output only the {k} best passage numbers, best first, comma-separated.")
    seen = []
    for i in (int(x) for x in re.findall(r"\d+", a or "")):
        if i < len(c) and i not in seen: seen.append(i)
    return [c[i] for i in seen[:k]] or c[:k]

# ---- data analysis: safe plan -> pandas/NumPy -> Plotly chart spec ----
def analyze_df(df, q):
    cols = [str(c) for c in df.columns]
    hint = ""
    try:
        num = df.select_dtypes("number")
        if num.shape[1] > 1:
            arr = num.corr().abs().to_numpy().copy(); np.fill_diagonal(arr, 0); i, j = np.unravel_index(np.nanargmax(arr), arr.shape)
            hint = f"\nStrongest numeric relationship: {num.columns[i]} vs {num.columns[j]} (r={num.corr().iloc[i, j]:.2f}). For 'most interesting' questions choose a scatter chart of this pair."
    except Exception: pass
    a = llm(f"Columns and types: {dict(zip(cols, df.dtypes.astype(str)))}{hint}\nQuestion: {q}", 'Plan a chart for the question. Output ONLY JSON like {"chart":"bar|line|scatter|hist|none","x":"col","y":"col or null","agg":"sum|mean|median|count|max|min|none"} using exact column names.')
    try: p = json.loads(re.search(r"\{.*\}", a or "", re.S).group(0))
    except Exception: p = {}
    x = p.get("x") if p.get("x") in cols else None; y = p.get("y") if p.get("y") in cols else None
    agg = p.get("agg") if p.get("agg") in ("sum", "mean", "median", "count", "max", "min") else None; ch = p.get("chart"); fig = None; out = ""
    try:
        if ch in ("bar", "line") and x:
            g = df.groupby(x)[y].agg(agg or "sum") if y and pd.api.types.is_numeric_dtype(df[y]) else df.groupby(x).size()
            g = g.sort_values(ascending=False).head(25) if ch == "bar" else g.sort_index().head(60)
            out = f"{ch} of {y or 'count'} by {x} ({agg or 'sum'}):\n{g.to_string()}"
            fig = {"data": [{"type": "bar" if ch == "bar" else "scatter", "mode": "lines+markers", "x": [str(i) for i in g.index], "y": [None if v != v else float(v) for v in g.values]}], "layout": {"title": f"{y or 'count'} by {x}"}}
        elif ch == "scatter" and x and y:
            d = df[[x, y]].dropna().head(500)
            fig = {"data": [{"type": "scatter", "mode": "markers", "x": d[x].tolist(), "y": d[y].tolist()}], "layout": {"title": f"{y} vs {x}", "xaxis": {"title": x}, "yaxis": {"title": y}}}
            out = f"Correlation {x} vs {y}: {d[x].corr(d[y]):.3f}"
        elif ch == "hist" and x:
            fig = {"data": [{"type": "histogram", "x": df[x].dropna().tolist()[:5000]}], "layout": {"title": f"Distribution of {x}"}}
            out = f"{x}: mean {df[x].mean():.3f}, median {df[x].median():.3f}, std {df[x].std():.3f}"
    except Exception as e: out = "(chart skipped: " + str(e)[:80] + ")"; fig = None
    num = df.select_dtypes("number")
    return f"Rows: {len(df)}, Columns: {cols}\nFirst rows:\n{df.head(5).to_string()}\nStats:\n{df.describe(include='all').to_string()[:2500]}\n" + (f"Correlations:\n{num.corr().round(2).to_string()[:1200]}\n" if num.shape[1] > 1 else "") + out, fig

# ---- routing + LangGraph agent graph ----
def route(u, q, b):
    has_docs = bool(db("select 1 from chunks where user_id=?", (u,), one=True)); has_ds = bool(b.dataset)
    opts = "CHAT, WEB" + (", DOCS" if has_docs else "") + (", DATA" if has_ds else "")
    sysm = ("Classify the user's latest message. Reply with ONE word from: " + opts + ". "
        "CHAT = conversation, greetings, statements about themselves, opinions, advice, brainstorming, writing, coding, maths, or follow-ups to earlier messages. "
        "WEB = factual questions about the world, current events, or anything where cited sources would help. "
        + ("DOCS = questions about the user's uploaded files. " if has_docs else "") + ("DATA = questions about the selected dataset (averages, totals, columns, charts). " if has_ds else ""))
    h = [{"role": r["role"], "content": r["content"]} for r in reversed(db("select role,content from msgs where user_id=? and conv_id=? order by id desc limit 4", (u, b.conv)))]
    w = re.search(r"CHAT|WEB|DOCS|DATA", (llm(q, sysm, h) or "").upper()); r = w.group(0).lower() if w else None
    if (r == "docs" and not has_docs) or (r == "data" and not has_ds): r = None
    return r or ("data" if has_ds and DATA_WORDS & set(q.lower().split()) else "docs" if has_docs else "web")

WHOLE = re.compile(r"\b(summari[sz]e|analy[sz]e|describe|overview|key points|main points|what(?:'s| is) (?:in|this))\b", re.I)
IMG_REQ = re.compile(r"\b(generate|create|make|draw|paint|design|show me)\b.{0,30}\b(image|picture|photo|illustration|logo|poster|wallpaper|painting|drawing)\b", re.I)
class St(TypedDict, total=False):
    u: int; b: Any; q: str; mode: str; src: list; prompt: str; system: str; fig: Any; info: str

def n_route(s):
    q = s["b"].question.strip(); mode = s["b"].mode
    if mode == "image" or (mode == "auto" and IMG_REQ.search(q)): mode = "image"
    elif mode == "chat" or (mode == "auto" and SMALL.fullmatch(q.lower())): mode = "chat"
    elif mode == "auto": mode = route(s["u"], q, s["b"])
    return {"q": q, "mode": mode}
def n_gather(s):
    u, b, q, mode = s["u"], s["b"], s["q"], s["mode"]
    if mode == "data":
        d = db("select * from docs where id=? and user_id=? and kind='dataset'", (b.dataset, u), one=True)
        if not d: raise HTTPException(404, "Select a dataset first")
        p = d["text"]; info, fig = analyze_df(pd.read_csv(p) if p.endswith(".csv") else pd.read_excel(p), q)
        return {"src": [{"doc": d["name"], "text": info[:300], "score": 1.0}], "info": info, "fig": fig}
    if mode == "docs" and WHOLE.search(q):  # "summarize / analyze this file": use the whole file, not keyword search
        ds = db("select id,name from docs where user_id=? and kind='document' order by id desc", (u,))
        d = next((x for x in ds if x["name"].rsplit(".", 1)[0].lower() in q.lower()), ds[0] if ds else None)
        if d: return {"src": [{"doc": d["name"], "text": c["text"], "score": 0.9} for c in db("select text from chunks where doc_id=? order by id limit 10", (d["id"],))]}
    rq = rewrite(u, q, b.conv)
    src = rag_agent(u, rq) if mode in ("docs", "research") else []
    if mode == "web": src = web(rq, 6)
    elif mode == "research": src = src + research_agent(rq)
    elif len(src) < 2: src = src + web(rq, 5)
    return {"src": rerank(rq, [x for x in src if x["score"] >= 0.15], 8 if mode == "research" else 5)}
def n_build(s):
    mode, src, q = s["mode"], s.get("src", []), s["q"]
    if mode == "image": return {"prompt": q, "system": ""}
    if mode == "chat": return {"prompt": q, "system": CHAT_SYS}
    if mode == "data":
        ft = ((s.get("fig") or {}).get("layout") or {}).get("title")
        return {"prompt": f"Dataset analysis (computed with pandas):\n{s['info']}\n\nChart shown to the user: {ft or 'none'}\n\nQuestion: {q}", "system": DATA_SYS}
    if not src: return {"prompt": q, "system": NOSRC_SYS}
    ctx = "\n\n".join(f"[{i+1}] ({x['doc']}) {x['text']}" for i, x in enumerate(src))
    ask = f"Write a concise research brief on: {q}\nUse the headings Summary, Key findings, Caveats. Cite sources like [1]." if mode == "research" else f"Question: {q}"
    return {"prompt": SRC_PROMPT.format(ctx=ctx, ask=ask) if STACK.get("langchain") else f"Sources:\n{ctx}\n\n{ask}", "system": SYS}
GRAPH = None
if STACK["langgraph"]:
    try:
        g = StateGraph(St); g.add_node("route", n_route); g.add_node("gather", n_gather); g.add_node("build", n_build)
        g.add_edge(START, "route"); g.add_conditional_edges("route", lambda s: "build" if s["mode"] in ("chat", "image") else "gather")
        g.add_edge("gather", "build"); g.add_edge("build", END); GRAPH = g.compile()
    except Exception: STACK["langgraph"] = False
def prepare(u, b):
    s = {"u": u, "b": b}
    if GRAPH: s = GRAPH.invoke(s)
    else:
        s.update(n_route(s))
        if s["mode"] not in ("chat", "image"): s.update(n_gather(s))
        s.update(n_build(s))
    return s["mode"], s.get("src", []), s["prompt"], s["system"], s.get("fig")

# ---- long-term memory (global facts) + per-chat summaries ----
PERSONAL = re.compile(r"\b(my|i am|i'm|i like|i love|i prefer|i work|i study|call me|remember)\b", re.I)
def mem_context(u, conv):
    f = [r["fact"] for r in db("select fact from facts where user_id=? order by id desc limit 15", (u,))]
    m = db("select summary from mem2 where conv_id=?", (conv,), one=True)
    return ("Long-term memory about the user (use only if relevant):\n- " + "\n- ".join(f) if f else "") + (("\n\nSummary of the earlier conversation: " + m["summary"]) if m and m["summary"] else "")
def mem_update(u, q, a, conv):
    try:
        if PERSONAL.search(q):
            r = llm(q, 'Extract durable facts about the user from this message as a JSON list of short strings (for example ["name is Akshat"]). Output [] if none.')
            for f in json.loads(re.search(r"\[.*\]", r or "", re.S).group(0))[:5]:
                f = str(f).strip()[:150]
                if f and not db("select 1 from facts where user_id=? and fact=?", (u, f), one=True): db("insert into facts(user_id,fact) values(?,?)", (u, f))
        n = db("select count(*) c from msgs where conv_id=?", (conv,), one=True)["c"]
        if n > 30 and n % 10 < 2:  # summarise everything except the last 12 messages of this chat
            cut = db("select id from msgs where conv_id=? order by id desc limit 1 offset 12", (conv,), one=True)["id"]
            m = db("select * from mem2 where conv_id=?", (conv,), one=True); upto = m["upto"] if m else 0
            old = db("select role,content from msgs where conv_id=? and id>? and id<=? order by id", (conv, upto, cut))
            if old:
                s = llm("\n".join(f"{r['role']}: {r['content'][:400]}" for r in old), "Summarise this conversation in under 120 words, keeping facts, names and decisions. Previous summary: " + (m["summary"] if m else "none"))
                if s: db("insert or replace into mem2(conv_id,summary,upto) values(?,?,?)", (conv, s, cut))
    except Exception: pass

# ---- evaluation: citation check + grounding score ----
def evaluate(out, src):
    cited = sorted({int(x) for x in re.findall(r"\[(\d+)\]", out)})
    ok = all(1 <= c <= len(src) for c in cited) if cited else True
    if not src: return {"grounded": None, "citations_ok": ok, "cited": cited}
    sv = set(re.findall(r"[a-z0-9]{4,}", " ".join(x["text"] for x in src).lower())); g = []
    for sent in (x for x in re.split(r"(?<=[.!?])\s+", out) if len(x.split()) > 5):
        w = set(re.findall(r"[a-z0-9]{4,}", sent.lower())); g.append(len(w & sv) / max(len(w), 1) >= .5)
    return {"grounded": round(sum(g) / len(g), 2) if g else None, "citations_ok": ok, "cited": cited}

import uuid
IMGDIR = DATA / "images"; IMGDIR.mkdir(exist_ok=True)
app.mount("/generated", StaticFiles(directory=IMGDIR), name="generated")
import random
IMG_ERR = ""
def make_image(prompt):  # Pollinations FLUX, retrying at smaller sizes / another model; remembers the last error
    global IMG_ERR
    pk = os.getenv("POLLINATIONS_API_KEY")
    url = ("https://gen.pollinations.ai/image/" if pk else "https://image.pollinations.ai/prompt/") + quote(prompt)
    for model, size in (("flux", 1024), ("flux", 768), ("turbo", 768)):
        try:
            r = httpx.get(url, params={"width": size, "height": size, "nologo": "true", "model": model, "seed": random.randint(1, 10**6), **({"key": pk} if pk else {})}, headers={"User-Agent": "Mozilla/5.0"}, timeout=50, follow_redirects=True)
            ct = r.headers.get("content-type", "")
            if r.status_code == 200 and ct.startswith("image"): return r.content, (".jpg" if "jp" in ct else ".webp" if "webp" in ct else ".png"), f"Pollinations ({model})"
            IMG_ERR = f"Pollinations {model} returned {r.status_code}"
        except Exception as e: IMG_ERR = f"Pollinations {model}: {type(e).__name__}"
    return None

@app.get("/api/convs")
def convs_list(u: int = Depends(user)): return [{"id": r["id"], "title": r["title"]} for r in db("select id,title from convs where user_id=? order by id desc limit 100", (u,))]
@app.get("/api/convs/{cid}/messages")
def conv_msgs(cid: int, u: int = Depends(user)):
    return [{"role": r["role"], "content": r["content"]} for r in db("select role,content from msgs where user_id=? and conv_id=? order by id", (u, cid))]
@app.delete("/api/convs/{cid}")
def conv_del(cid: int, u: int = Depends(user)):
    db("delete from msgs where user_id=? and conv_id=?", (u, cid)); db("delete from mem2 where conv_id=?", (cid,)); db("delete from convs where id=? and user_id=?", (cid, u)); return {"ok": True}

@app.post("/api/ask_stream")
def ask_stream(b: Ask, u: int = Depends(user)):
    t0 = time.time()
    if not b.conv or not db("select 1 from convs where id=? and user_id=?", (b.conv, u), one=True):
        b.conv = db("insert into convs(user_id,title) values(?,?)", (u, b.question.strip()[:40] or "New chat"))
    mode, src, prompt, system, fig = prepare(u, b)
    mc = mem_context(u, b.conv); system = system + ("\n\n" + mc if mc else "")
    m = db("select upto from mem2 where conv_id=?", (b.conv,), one=True); upto = m["upto"] if m else 0
    hist = [{"role": r["role"], "content": r["content"]} for r in reversed(db("select role,content from msgs where conv_id=? and id>? order by id desc limit ?", (b.conv, upto, 12 if mode == "chat" else 2)))]
    def save(out):
        db("insert into msgs(user_id,role,content,conv_id) values(?,?,?,?)", (u, "user", b.question.strip(), b.conv)); db("insert into msgs(user_id,role,content,conv_id) values(?,?,?,?)", (u, "assistant", out, b.conv))
    def gen():
        yield json.dumps({"t": "meta", "mode": mode, "conv": b.conv, "sources": src, "reliability": verify_agent(src) if src else {"level": "Low", "score": 0}}) + "\n"
        if mode == "image":
            res = make_image((llm(b.question, "Turn the request into one detailed image-generation prompt for the FLUX model: state the subject, setting, composition, lighting, camera or art style and mood, then end with: highly detailed, sharp focus, professional quality. Keep any style the user asked for. No text or letters in the image. Output only the prompt, max 90 words.") or b.question)[:450])
            if res:
                name = uuid.uuid4().hex + res[1]; (IMGDIR / name).write_bytes(res[0]); out = f"[[img:/generated/{name}]]\n\n*Made with {res[2]}.*"
            else: out = f"I couldn't create the image ({IMG_ERR}). Please try again in a minute, or use a shorter prompt."
            save(out); yield json.dumps({"t": "tok", "v": out}) + "\n"; yield json.dumps({"t": "done", "eval": {"grounded": None, "first_s": round(time.time() - t0, 2)}}) + "\n"; return
        if fig: yield json.dumps({"t": "chart", "fig": fig}, default=str) + "\n"
        out, first, used = "", None, []
        if mode == "chat" and TOOLISH.search(b.question):
            msgs, used = tool_loop([{"role": "system", "content": system}, *hist, {"role": "user", "content": prompt}]); stream = llm_stream("", "", messages=msgs)
        else: stream = llm_stream(prompt, system, hist)
        for t in stream:
            first = first or time.time() - t0; out += t; yield json.dumps({"t": "tok", "v": t}) + "\n"
        if not out:
            out = "Hi! Ask me anything, or upload a file and ask about it." if mode == "chat" else "No LLM connected. Most relevant passages:\n\n" + "\n\n".join(f"[{i+1}] {x['text']}" for i, x in enumerate(src[:3]))
            yield json.dumps({"t": "tok", "v": out}) + "\n"
        save(out)
        ev = {**evaluate(out, src), "first_s": round(first or 0, 2), "total_s": round(time.time() - t0, 2), "tools": used}
        db("insert into evals(user_id,mode,grounded,cites_ok,first_s,total_s) values(?,?,?,?,?,?)", (u, mode, ev["grounded"], int(ev["citations_ok"]), ev["first_s"], ev["total_s"]))
        threading.Thread(target=mem_update, args=(u, b.question.strip(), out, b.conv), daemon=True).start()
        yield json.dumps({"t": "done", "eval": ev}) + "\n"
    return StreamingResponse(gen(), media_type="application/x-ndjson", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

@app.get("/api/eval")
def eval_summary(u: int = Depends(user)):
    r = db("select count(*) n, avg(grounded) grounded, avg(cites_ok) citations_ok, avg(first_s) first_word_s, avg(total_s) total_s from evals where user_id=?", (u,), one=True)
    return {k: (round(r[k], 2) if r[k] is not None else None) for k in r.keys()}

@app.get("/api/stack")
def stack():
    return {**STACK, "tavily": bool(os.getenv("TAVILY_API_KEY")), "brave": bool(os.getenv("BRAVE_API_KEY")), "firecrawl": bool(os.getenv("FIRECRAWL_API_KEY")), "models": models(),
            "note": "false = not installed, blocked, or not configured (the app falls back automatically)"}

app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="ui")
