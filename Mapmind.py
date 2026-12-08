"""
Quantum AI - Spatial RAG Assistant  (v4, web edition)

Run it:
    pip install -r requirements.txt
    python rag4.py            ->  opens http://127.0.0.1:8000

Keep rag4.py, index.html, vector_db/ and knowledge.db in the same folder.

What's new vs rag2.py / rag3.py
-------------------------------
Interface
  * A real chat page (streaming answers, markdown, clickable [1] citations)
  * "Train" button in the top-right corner: type, paste or load a file, and it is
    saved to knowledge.db and used in answers immediately. Saved entries can be
    reviewed and deleted from the same panel.
  * Friendly greetings (hello, good morning, namaste, thanks, bye ...) answered
    instantly, and "Hi, what is X?" gets a greeting AND an answer
  * Suggested follow-up questions you can click
  * Light / dark theme follows your system

Better results
  * Hybrid retrieval: FAISS (meaning) + BM25 (exact words, codes, numbers), merged
    with Reciprocal Rank Fusion, then re-ranked by the cross-encoder
  * Questions are rewritten into a clean English search query (follow-ups such as
    "and the second one?" and Hindi / Hinglish questions work)
  * Chat history is used; answers come back in the language you wrote in
  * Irrelevant passages are skipped instead of forcing the model to guess
  * Models and vector DB are loaded once, not on every question

Compatibility
  * vector_db/ is only read, never modified
  * knowledge.db uses the same table as rag3.py, so anything taught with /train
    there shows up here
"""

import json
import math
import os
import pickle
import random
import re
import sqlite3
import threading
import time
import webbrowser
from collections import Counter
from datetime import datetime
from pathlib import Path

# Everything (vector_db, knowledge.db, index.html) is looked up next to this file.
BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request, send_from_directory
from groq import Groq

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env")

groq_client = Groq(api_key=GROQ_API_KEY)

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder


# ============================================================
# CONFIGURATION
# ============================================================

VECTOR_DB_PATH = Path("vector_db")
INDEX_PATH = VECTOR_DB_PATH / "index.faiss"
CHUNKS_PATH = VECTOR_DB_PATH / "chunks.pkl"

# Everything you teach the AI with the Train button is stored here
KNOWLEDGE_DB_PATH = Path("knowledge.db")

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
REASONING_EFFORT = "low"          # "low" | "medium" | "high"  (gpt-oss models only)

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RETRIEVE_K = 20                   # candidates taken from EACH search (meaning / keywords)
RERANK_POOL = 20                  # merged candidates sent to the cross-encoder
FINAL_K = 4                       # best passages kept after reranking

# Cross-encoder score below this = "not related". Raise it (e.g. -2) if the
# AI answers things it shouldn't; lower it (e.g. -6) if it says "not found" too often.
MIN_RERANK_SCORE = -4.0

ENABLE_QUERY_REWRITE = True       # 1 extra fast LLM call, big accuracy gain
MAX_HISTORY = 10
HISTORY_TURNS_IN_PROMPT = 3
ANSWER_MAX_TOKENS = 1500
CHUNK_MAX_CHARS = 700             # size of the passages created by Train

HOST = "127.0.0.1"
PORT = int(os.getenv("PORT", "8000"))


# ============================================================
# TEXT HELPERS
# ============================================================

def sigmoid(x):
    x = max(-30.0, min(30.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def time_greeting():
    hour = datetime.now().hour
    if hour < 12:
        return "Good morning"
    if hour < 17:
        return "Good afternoon"
    return "Good evening"


# ============================================================
# SMALL TALK  (greetings work instantly, no search / API call)
# ============================================================

_GREETING_EMOJI = {"morning": "☀️", "afternoon": "🌤️", "evening": "🌆"}

_LEADING_HELLO = re.compile(
    r"^(hi+|hello+|hey+|heya|hola|namaste|namaskar|yo|"
    r"good\s+(?:morning|afternoon|evening))\b"
    r"(?:\s+(?:there|everyone|friend|team|quantum\s+ai|quantum))?[\s,!.:;-]*",
    re.IGNORECASE,
)
_HELLO = re.compile(r"(?:gm|yo)")
_HOW_ARE_YOU = re.compile(
    r"(?:how are you(?: doing| today)?|how do you do|hows it going|whats up|wassup|sup|"
    r"kaise ho(?: aap)?|kese ho|kya haal(?: hai)?)"
)
_THANKS = re.compile(
    r"(?:thanks|thank you|thx|ty|cheers|shukriya|dhanyavaad|dhanyawad)"
    r"(?: so much| very much| a lot)?"
)
_BYE = re.compile(
    r"(?:bye|goodbye|good night|see you|see ya|cya|take care|alvida)(?: \w+){0,2}"
)
_ACK = re.compile(r"(?:ok|okay|cool|nice|great|awesome|got it|alright|perfect|sure|makes sense)")
_ABOUT = re.compile(
    r"(?:who are you|what are you|what is your name|whats your name|what can you do|"
    r"what do you do|how can you help(?: me)?|help me|help)"
)


def _normalize(text):
    t = re.sub(r"[^\w\s']", " ", text.lower()).replace("'", "")
    t = re.sub(r"\s+", " ", t).strip()
    return re.sub(r"\s+quantum(?: ai)?$", "", t)


def greeting_opener(word):
    """'good evening' -> 'Good evening! 🌆', 'namaste' -> 'Namaste! 🙏', ..."""
    match = re.search(r"good\s+(morning|afternoon|evening)", word.lower())
    if match:
        part = match.group(1)
        return f"Good {part}! {_GREETING_EMOJI[part]}"
    if word.lower().startswith(("namaste", "namaskar")):
        return "Namaste! 🙏"
    return random.choice(["Hello! 👋", "Hi there! 👋", "Hey! 😊"])


def small_talk(text):
    """Friendly reply for thanks / how are you / who are you / bye, else None."""
    t = _normalize(text)
    if not t:
        return None

    if _HELLO.fullmatch(t):
        return (
            f"{greeting_opener(t)} I'm Quantum AI. Ask me anything about your documents "
            "and I'll show you exactly where the answer came from."
        )
    if _HOW_ARE_YOU.fullmatch(t):
        return "I'm doing great, thanks for asking! 😊 What would you like to know today?"
    if _THANKS.fullmatch(t):
        return random.choice([
            "You're welcome! 😊 Anything else I can look up for you?",
            "Happy to help! Ask me anything else.",
        ])
    if _BYE.fullmatch(t):
        if t.startswith("good night"):
            return "Good night! 🌙 Come back any time."
        return "Goodbye! 👋 Come back any time."
    if _ACK.fullmatch(t):
        return "Anytime! Let me know what else you'd like to check."
    if _ABOUT.fullmatch(t):
        return (
            "I'm Quantum AI ⚛ I search your documents, pick the most relevant passages "
            "and explain the answer in simple words, with sources you can check. "
            "If I'm missing something, use **Train** in the top-right corner to teach me."
        )
    return None


def route_message(message):
    """
    Decide what to do with a chat message.
    Returns (reply, preface, question):
      reply    - instant answer, no search needed (greeting, thanks, ...)
      preface  - short greeting to show before a real answer ("Good evening! 🌆")
      question - the text to search for
    """
    text = message.strip()
    preface, rest = None, text

    match = _LEADING_HELLO.match(text)
    if match:
        preface = greeting_opener(match.group(1))
        rest = text[match.end():].strip()
        if not rest:
            return (
                f"{preface} I'm Quantum AI. Ask me anything about your documents, "
                "and I'll find the answer and show you exactly where it came from.",
                None,
                "",
            )

    reply = small_talk(rest)
    if reply:
        return (f"{preface} {reply}" if preface else reply), None, ""

    return None, preface, rest


# ============================================================
# SOURCE TITLE DETECTION
# ============================================================

TITLE_PATTERNS = [
    r"^\d+\.\s+(.+)",
    r"^#+\s+(.+)",
    r"^(.*Matrix)$",
    r"^(.*Flow Chart)$",
    r"^(.*Rules.*)$",
    r"^(.*Conditions.*)$",
]
SKIP_PREFIXES = ("> 6", "OPEN", "CLOSED", "Active")


def get_source_title(chunk, number):
    rows = [r.strip() for r in chunk.splitlines() if r.strip()]

    for row in rows[:15]:
        clean = re.sub(r"[*_`#]+", "", row).strip()
        for pattern in TITLE_PATTERNS:
            match = re.search(pattern, clean, re.IGNORECASE)
            if match:
                title = match.group(1 if match.lastindex else 0).strip()
                if 5 <= len(title) <= 80:
                    return title

    for row in rows:
        clean = re.sub(r"[*_`]+", "", row).strip()
        if len(clean) >= 15 and not clean.startswith(SKIP_PREFIXES):
            return clean if len(clean) <= 70 else clean[:67] + "..."

    return f"Retrieved Document {number}"


# ============================================================
# SEARCH: BM25 (keywords) + PASSAGE STORE + RANK FUSION
# ============================================================

_STOPWORDS = frozenset(
    "a an and are as at be by for from has have how i in is it its of on or that the "
    "this to was were what when where which who why will with you your".split()
)


def tokenize(text):
    return [t for t in re.findall(r"\w+", text.lower()) if t not in _STOPWORDS]


class BM25:
    """Small keyword-search index (catches exact terms, codes and numbers)."""

    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.n = len(texts)
        self.doc_len = []
        self.postings = {}          # term -> [(doc_id, term_frequency)]

        for doc_id, text in enumerate(texts):
            tokens = tokenize(text)
            self.doc_len.append(len(tokens))
            for term, freq in Counter(tokens).items():
                self.postings.setdefault(term, []).append((doc_id, freq))

        self.avg_len = (sum(self.doc_len) / self.n) if self.n else 0.0

    def search(self, query, k):
        if not self.n:
            return []
        avg_len = self.avg_len or 1.0
        scores = {}
        for term in set(tokenize(query)):
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = math.log(1 + (self.n - len(postings) + 0.5) / (len(postings) + 0.5))
            for doc_id, freq in postings:
                norm = freq + self.k1 * (1 - self.b + self.b * self.doc_len[doc_id] / avg_len)
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * freq * (self.k1 + 1) / norm
        ranked = sorted(scores, key=scores.get, reverse=True)
        return ranked[:k]


class PassageStore:
    """A list of passages searchable by meaning (FAISS) and by keywords (BM25)."""

    def __init__(self, texts, index):
        self.texts = texts
        self.index = index          # faiss index, or None
        self.bm25 = BM25(texts)

    def by_meaning(self, query_vec, k):
        if self.index is None or self.index.ntotal == 0:
            return []
        _, ids = self.index.search(query_vec, min(k, self.index.ntotal))
        return [int(i) for i in ids[0] if 0 <= i < len(self.texts)]

    def by_keywords(self, query, k):
        return self.bm25.search(query, k)


def reciprocal_rank_fusion(rankings, k=60):
    """Merge several ranked lists: items ranked high in ANY list rise to the top."""
    scores = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


# ============================================================
# TRAINED-KNOWLEDGE CHUNKING
# ============================================================

def split_long(text, max_chars):
    """Split one very long line into sentence-sized pieces."""
    if len(text) <= max_chars:
        return [text]

    pieces, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        while len(sentence) > max_chars:          # a single huge sentence
            cut = sentence.rfind(" ", 0, max_chars)
            if cut <= 0:
                cut = max_chars
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if current and len(current) + len(sentence) + 1 > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return [p for p in pieces if p]


def make_chunks(title, content, max_chars=CHUNK_MAX_CHARS):
    """Split taught information into search-friendly passages (title kept on each)."""
    rows = []
    for row in content.splitlines():
        row = row.strip()
        if row:
            rows.extend(split_long(row, max_chars))

    chunks, current = [], ""
    for row in rows:
        if current and len(current) + len(row) + 1 > max_chars:
            chunks.append(current)
            current = row
        else:
            current = f"{current}\n{row}" if current else row
    if current:
        chunks.append(current)

    return [f"{title}\n{c}" if title else c for c in chunks]


# ============================================================
# RAG ENGINE  (models + vector DB + taught knowledge)
# ============================================================

class RagEngine:
    """Loaded once at start-up. Every public method is safe to call from any thread."""

    def __init__(self):
        self.lock = threading.RLock()
        self.warning = ""

        print("⏳ Loading embedding model...")
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        print("⏳ Loading reranker model...")
        self.reranker = CrossEncoder(RERANKER_MODEL)
        self.dim = self.embedder.get_sentence_embedding_dimension()

        self.base = self._load_base()

        # Taught knowledge lives in its own small index, so your original
        # vector_db files are never modified.
        self.t_texts, self.t_meta = [], []
        self.t_vecs = np.zeros((0, self.dim), dtype="float32")
        self.trained = PassageStore([], None)

        self.db = sqlite3.connect(KNOWLEDGE_DB_PATH, check_same_thread=False)
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS knowledge (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   title TEXT,
                   content TEXT NOT NULL UNIQUE,
                   created_at TEXT DEFAULT CURRENT_TIMESTAMP
               )"""
        )
        self.db.commit()
        self._load_trained()

    # ---- loading ----------------------------------------------------------

    def _load_base(self):
        if not (INDEX_PATH.exists() and CHUNKS_PATH.exists()):
            self.warning = (
                "No document index found in vector_db/. "
                "You can still teach Quantum AI with the Train button."
            )
            print("⚠", self.warning)
            return PassageStore([], None)

        index = faiss.read_index(str(INDEX_PATH))
        with open(CHUNKS_PATH, "rb") as f:
            chunks = [str(c) for c in pickle.load(f)]

        if index.d != self.dim:
            self.warning = (
                f"The FAISS index has {index.d} dimensions but {EMBEDDING_MODEL} produces "
                f"{self.dim}. Searching by keywords only until the index is rebuilt."
            )
            print("⚠", self.warning)
            index = None
        return PassageStore(chunks, index)

    def _load_trained(self):
        rows = self.db.execute("SELECT id, title, content FROM knowledge ORDER BY id").fetchall()
        for entry_id, title, content in rows:
            self._append_taught(entry_id, title or "", content, embed=False)
        if self.t_texts:
            vectors = self._embed(self.t_texts)
            faiss.normalize_L2(vectors)
            self.t_vecs = vectors
        self._rebuild_trained_store()

    def _append_taught(self, entry_id, title, content, embed=True):
        pieces = make_chunks(title, content)
        if embed and pieces:
            vectors = self._embed(pieces)
            faiss.normalize_L2(vectors)
            self.t_vecs = np.vstack([self.t_vecs, vectors])
        self.t_texts.extend(pieces)
        self.t_meta.extend({"entry_id": entry_id, "title": title} for _ in pieces)
        return len(pieces)

    def _rebuild_trained_store(self):
        index = faiss.IndexFlatIP(self.dim)
        if len(self.t_vecs):
            index.add(self.t_vecs)
        self.trained = PassageStore(list(self.t_texts), index)

    def _embed(self, texts):
        vectors = self.embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return np.ascontiguousarray(vectors.astype("float32"))

    # ---- teaching ---------------------------------------------------------

    def learn(self, title, content):
        """Save new information. Returns {'id', 'chunks'}, or None if already known."""
        with self.lock:
            cursor = self.db.execute(
                "INSERT OR IGNORE INTO knowledge (title, content) VALUES (?, ?)",
                (title, content),
            )
            self.db.commit()
            if cursor.rowcount == 0:
                return None
            added = self._append_taught(cursor.lastrowid, title, content)
            self._rebuild_trained_store()
            return {"id": cursor.lastrowid, "chunks": added}

    def forget(self, entry_id):
        """Delete one taught entry. Returns False if it doesn't exist."""
        with self.lock:
            cursor = self.db.execute("DELETE FROM knowledge WHERE id = ?", (entry_id,))
            self.db.commit()
            if cursor.rowcount == 0:
                return False
            keep = [i for i, m in enumerate(self.t_meta) if m["entry_id"] != entry_id]
            self.t_texts = [self.t_texts[i] for i in keep]
            self.t_meta = [self.t_meta[i] for i in keep]
            self.t_vecs = self.t_vecs[keep] if keep else np.zeros((0, self.dim), dtype="float32")
            self._rebuild_trained_store()
            return True

    def entries(self):
        with self.lock:
            rows = self.db.execute(
                "SELECT id, title, content, created_at FROM knowledge ORDER BY id DESC"
            ).fetchall()
            counts = Counter(m["entry_id"] for m in self.t_meta)
        return [
            {
                "id": entry_id,
                "title": title or "",
                "preview": content[:220],
                "passages": counts.get(entry_id, 0),
                "created_at": created_at,
            }
            for entry_id, title, content, created_at in rows
        ]

    def stats(self):
        with self.lock:
            entries = len({m["entry_id"] for m in self.t_meta})
            return {
                "model": GROQ_MODEL,
                "passages": len(self.base.texts),
                "taught_entries": entries,
                "taught_passages": len(self.t_texts),
                "warning": self.warning,
            }

    # ---- retrieval: meaning + keywords -> fusion -> rerank ---------------

    def retrieve(self, search_query):
        with self.lock:
            query_vec = self._embed([search_query])
            normalized = query_vec.copy()
            faiss.normalize_L2(normalized)

            fused = reciprocal_rank_fusion([
                [("docs", i) for i in self.base.by_meaning(query_vec, RETRIEVE_K)],
                [("docs", i) for i in self.base.by_keywords(search_query, RETRIEVE_K)],
                [("trained", i) for i in self.trained.by_meaning(normalized, RETRIEVE_K)],
                [("trained", i) for i in self.trained.by_keywords(search_query, RETRIEVE_K)],
            ])

            candidates, seen = [], set()
            for origin, i in fused:
                store = self.base if origin == "docs" else self.trained
                text = store.texts[i]
                if text in seen:
                    continue
                seen.add(text)
                candidate = {"chunk": text, "origin": origin}
                if origin == "trained":
                    candidate["title_hint"] = self.t_meta[i]["title"]
                candidates.append(candidate)
                if len(candidates) >= RERANK_POOL:
                    break

            if not candidates:
                return []

            scores = self.reranker.predict(
                [(search_query, c["chunk"]) for c in candidates],
                show_progress_bar=False,
            )

        for candidate, score in zip(candidates, scores):
            candidate["score"] = float(score)
            candidate["relevance"] = sigmoid(float(score))

        candidates.sort(key=lambda c: c["score"], reverse=True)
        top = [c for c in candidates[:FINAL_K] if c["score"] >= MIN_RERANK_SCORE]

        for n, candidate in enumerate(top, start=1):
            if candidate["origin"] == "trained":
                first = candidate.get("title_hint") or candidate["chunk"].splitlines()[0]
                candidate["title"] = first if len(first) <= 70 else first[:67] + "..."
            else:
                candidate["title"] = get_source_title(candidate["chunk"], n)
        return top


engine = None      # created in init() so the module can be imported cheaply


def init():
    global engine
    engine = RagEngine()
    return engine


# ============================================================
# GROQ  (query rewrite + streamed answer)
# ============================================================

def _groq_create(messages, max_tokens, temperature, stream):
    kwargs = dict(
        model=GROQ_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=stream,
    )
    if "gpt-oss" in GROQ_MODEL:
        try:
            return groq_client.chat.completions.create(
                **kwargs, extra_body={"reasoning_effort": REASONING_EFFORT}
            )
        except Exception:
            pass    # older SDK / API without reasoning_effort -> retry plain
    return groq_client.chat.completions.create(**kwargs)


def groq_chat(messages, max_tokens, temperature):
    response = _groq_create(messages, max_tokens, temperature, stream=False)
    return (response.choices[0].message.content or "").strip()


def format_history(history, turns=HISTORY_TURNS_IN_PROMPT, answer_chars=400):
    rows = []
    for turn in history[-turns:]:
        rows.append(f"User: {turn['question']}")
        rows.append(f"Assistant: {turn['answer'][:answer_chars]}")
    return "\n".join(rows) or "(no previous messages)"


def rewrite_query(question, history):
    """Turn the user's message into a standalone English search query."""
    if not ENABLE_QUERY_REWRITE:
        return question

    prompt = f"""Rewrite the user's LATEST MESSAGE as ONE standalone English search query for a document search.
- Use the conversation to resolve words like "it", "that", "the second one".
- Translate Hindi / Hinglish into English.
- Keep names, numbers and technical terms exactly as written.
- Output ONLY the query. No quotes, no explanation.

CONVERSATION:
{format_history(history)}

LATEST MESSAGE: {question}"""

    try:
        out = groq_chat([{"role": "user", "content": prompt}], max_tokens=300, temperature=0)
        out = out.splitlines()[0].strip().strip("\"'`") if out else ""
        return out if 3 <= len(out) <= 300 else question
    except Exception:
        return question


SYSTEM_PROMPT = """You are Quantum AI - a warm, clear and helpful assistant that answers ONLY from the numbered sources provided.

STYLE
- Friendly and confident. Simple words, short sentences. No filler such as "Based on the sources".
- Reply in the SAME language the user wrote in (English, Hindi, or Hinglish in Roman script).
- Start straight with the answer (1-3 short sentences). If conditions, steps or details matter, add a short bullet list ("- " bullets, at most 6, one line each). Use **bold** sparingly for key terms. No headings.
- After each claim, cite the supporting source number(s) like [1] or [1][3]. Never write the word "Source".

GROUNDING
- Use ONLY the sources. Never invent facts, numbers, names or steps, and do not add requirements the sources do not state.
- Keep the terminology used in the documents.
- If the sources answer only part of the question, give the supported part and say what is missing.
- Sources marked (taught) were added by the user and are newer. If sources conflict, prefer them.
- If the sources do not answer the question at all, reply with exactly: NOT_FOUND

FOLLOW-UPS
- After the answer, leave a blank line, then a line "FOLLOWUPS:" and two short follow-up questions the sources can answer, one per line, each starting with "- ".
- Skip FOLLOWUPS when the reply is NOT_FOUND."""


def stream_answer(question, results, history):
    """Yield the answer text piece by piece."""
    context = "\n\n".join(
        f"[{i}]{' (taught)' if r['origin'] == 'trained' else ''}\n{r['chunk']}"
        for i, r in enumerate(results, start=1)
    )
    user_message = (
        f"CONVERSATION SO FAR:\n{format_history(history)}\n\n"
        f"USER QUESTION:\n{question}\n\n"
        f"SOURCES:\n{context}"
    )
    completion = _groq_create(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        max_tokens=ANSWER_MAX_TOKENS,
        temperature=0.3,
        stream=True,
    )
    for chunk in completion:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


# ============================================================
# CHAT PIPELINE  (yields newline-delimited JSON events)
# ============================================================

NOT_FOUND_TEXT = (
    "I couldn't find a reliable answer to that in my documents.\n\n"
    "Try rephrasing with more specific words, or teach me the answer so I know it next time."
)


def public_sources(results):
    return [
        {
            "n": n,
            "title": r["title"],
            "text": r["chunk"][:1500],
            "relevance": round(r["relevance"] * 100),
            "origin": r["origin"],
        }
        for n, r in enumerate(results, start=1)
    ]


def _event(**payload):
    return json.dumps(payload, ensure_ascii=False) + "\n"


def chat_events(message, history):
    started = time.time()
    try:
        reply, preface, question = route_message(message)

        if reply:
            yield _event(type="token", text=reply)
            yield _event(type="done", instant=True)
            return

        if preface:
            yield _event(type="token", text=preface + "\n\n")

        search_query = question
        if ENABLE_QUERY_REWRITE:
            yield _event(type="status", text="Understanding your question")
            search_query = rewrite_query(question, history)

        yield _event(type="status", text="Searching your documents")
        results = engine.retrieve(search_query)

        if not results:
            yield _event(type="notfound", text=NOT_FOUND_TEXT, search_query=search_query)
            yield _event(type="done")
            return

        sources = public_sources(results)
        yield _event(type="sources", sources=sources)
        yield _event(type="status", text="Writing your answer")

        # Hold back the first few characters so a bare "NOT_FOUND" never flashes on screen.
        buffer, decided, answered = "", False, False
        for piece in stream_answer(question, results, history):
            if decided:
                yield _event(type="token", text=piece)
                continue
            buffer += piece
            if len(buffer.strip()) >= len("NOT_FOUND"):
                decided = True
                if buffer.strip().upper().startswith("NOT_FOUND"):
                    yield _event(type="notfound", text=NOT_FOUND_TEXT,
                                 search_query=search_query, closest=True)
                    yield _event(type="done")
                    return
                answered = True
                yield _event(type="token", text=buffer)

        if not decided:
            text = buffer.strip()
            if not text:
                yield _event(type="error", text="The model returned an empty answer. Please try again.")
                return
            if text.upper().startswith("NOT_FOUND"):
                yield _event(type="notfound", text=NOT_FOUND_TEXT,
                             search_query=search_query, closest=True)
                yield _event(type="done")
                return
            yield _event(type="token", text=buffer)
            answered = True

        yield _event(
            type="done",
            search_query=search_query,
            elapsed=round(time.time() - started, 1),
            answered=answered,
        )

    except Exception as error:
        yield _event(
            type="error",
            text="Sorry, I couldn't get an answer right now. Please try again in a moment.",
            detail=f"{type(error).__name__}: {error}",
        )


def clean_history(raw):
    """Accept only [{question, answer}, ...] from the browser."""
    history = []
    if isinstance(raw, list):
        for turn in raw[-MAX_HISTORY:]:
            if isinstance(turn, dict):
                question = str(turn.get("question", "")).strip()[:1000]
                answer = str(turn.get("answer", "")).strip()[:2000]
                if question and answer:
                    history.append({"question": question, "answer": answer})
    return history


# ============================================================
# WEB APP
# ============================================================

app = Flask(__name__)
try:
    app.json.ensure_ascii = False
except AttributeError:      # older Flask
    pass


@app.get("/")
def home():
    return send_from_directory(BASE_DIR, "index.html")


@app.get("/api/status")
def api_status():
    return jsonify(engine.stats())


@app.post("/api/chat")
def api_chat():
    data = request.get_json(silent=True) or {}
    message = str(data.get("message", "")).strip()[:2000]
    if not message:
        return jsonify(error="Please type a question."), 400

    return Response(
        chat_events(message, clean_history(data.get("history"))),
        mimetype="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/knowledge")
def api_knowledge():
    return jsonify(entries=engine.entries())


@app.post("/api/train")
def api_train():
    data = request.get_json(silent=True) or {}
    title = str(data.get("title", "")).strip()[:120]
    content = str(data.get("content", "")).replace("\r\n", "\n").strip()

    if len(content) < 10:
        return jsonify(error="Add a little more information (at least 10 characters)."), 400
    if len(content) > 60000:
        return jsonify(error="That's too long for one entry. Split it into smaller entries."), 400

    result = engine.learn(title, content)
    if result is None:
        return jsonify(error="Quantum AI already knows exactly this."), 409
    return jsonify(result), 201


@app.delete("/api/knowledge/<int:entry_id>")
def api_forget(entry_id):
    if not engine.forget(entry_id):
        return jsonify(error="That entry no longer exists."), 404
    return jsonify(ok=True)


# ============================================================
# MAIN
# ============================================================

def main():
    print("\n⚛  QUANTUM AI  -  starting up\n")
    init()

    stats = engine.stats()
    print(f"✓ {stats['passages']} passages ready"
          + (f" + {stats['taught_passages']} taught by you" if stats["taught_passages"] else ""))

    url = f"http://127.0.0.1:{PORT}"
    print(f"✓ Open {url}  (Ctrl+C to stop)\n")
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host=HOST, port=PORT, threaded=True, debug=False)


if __name__ == "__main__":
    main()
