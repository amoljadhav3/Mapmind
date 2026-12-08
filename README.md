🧠 MapMind – AI-Powered RAG Assistant

An intelligent document-based AI assistant that helps employees find accurate information from company knowledge bases using Retrieval-Augmented Generation (RAG).

📌 Project Overview

MapMind is an AI-powered RAG assistant designed to simplify access to organizational knowledge. It allows employees to ask questions in natural language and receive relevant, context-aware answers from available documents.

The system combines semantic search, keyword-based retrieval, and Large Language Models (LLMs) to improve information discovery, reduce repetitive employee queries, and make knowledge sharing more efficient.

🚀 Key Features

- AI-Powered Q&A: Ask questions and receive context-aware answers.
- Hybrid Search: Combines FAISS semantic search and BM25 keyword search.
- Intelligent Retrieval: Uses Reciprocal Rank Fusion and Cross-Encoder reranking.
- Document-Based Responses: Generates answers grounded in retrieved information.
- Knowledge Training: Add, review, and delete knowledge through the Train interface.
- Conversation History: Supports contextual follow-up questions.
- Multilingual Interaction: Supports English, Hindi, and Hinglish queries.
- Source Citations: Displays references to help users verify answers.
- Interactive Interface: Chat interface with light and dark themes.

🛠️ Tech Stack

Category| Technologies
Programming Language| Python
Frontend| HTML, CSS, JavaScript
Backend| Flask
AI / LLM| Groq API
RAG Framework| Custom RAG Pipeline
Vector Search| FAISS
Embeddings| Sentence Transformers
Reranking| Cross-Encoder
Database| SQLite
Search Algorithm| BM25

🏗️ Project Architecture

1. Document Processing: Knowledge documents are processed into searchable passages.
2. Embedding Generation: Sentence Transformers generate vector embeddings.
3. Hybrid Retrieval: FAISS and BM25 retrieve relevant passages.
4. Rank Fusion: Reciprocal Rank Fusion combines search results.
5. Reranking: Cross-Encoder selects the most relevant passages.
6. Answer Generation: Groq-powered LLM generates answers using retrieved context.
7. Response Delivery: Answers are displayed with source references.

📂 Project Structure

Mapmind/
│
├── Mapmind.py
├── ingest.py
├── index.html
├── Spatial Rag.pdf
├── knowledge.db
├── requirements.txt
├── vector_db/
│   ├── index.faiss
│   └── chunks.pkl
├── .env
└── README.md

⚙️ Installation & Setup

1. Clone the repository

git clone https://github.com/amoljadhav3/Mapmind.git
cd Mapmind

2. Create a virtual environment

python -m venv venv

3. Activate the environment

Windows:

venv\Scripts\activate

4. Install dependencies

pip install -r requirements.txt

5. Configure environment variables

Create a ".env" file:

GROQ_API_KEY=your_groq_api_key

6. Run the application

python Mapmind.py

Open your browser:

http://127.0.0.1:8000

🎯 Project Objective

The primary objective of MapMind is to build an intelligent knowledge assistant that improves organizational information accessibility, minimizes repetitive questions, and helps employees find relevant information efficiently.

👨‍💻 Developer

Amol Jadhav

- GitHub: "@amoljadhav3" (https://github.com/amoljadhav3)
- Project: "MapMind Repository" (https://github.com/amoljadhav3/Mapmind)

---

⭐ If you find this project interesting, consider giving it a star!

Built with Python, RAG, and Generative AI.
