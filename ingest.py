from pathlib import Path

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import pickle


PDF_PATH = Path("data/Spatial Rag.pdf")
VECTOR_DB_PATH = Path("vector_db")


def load_pdf(pdf_path: Path) -> str:
    """Extract text from PDF."""

    reader = PdfReader(str(pdf_path))

    pages = []

    for page in reader.pages:
        text = page.extract_text()

        if text:
            pages.append(text)

    return "\n\n".join(pages)


def create_chunks(text: str):
    """Split document into smaller chunks."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    return splitter.split_text(text)


def create_vector_database(chunks):
    """Create embeddings and store them in FAISS."""

    print("\nLoading embedding model...")

    model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    print("Creating embeddings...")

    embeddings = model.encode(
        chunks,
        show_progress_bar=True
    )

    embeddings = embeddings.astype("float32")

    print("Creating FAISS index...")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    VECTOR_DB_PATH.mkdir(exist_ok=True)

    faiss.write_index(
        index,
        str(VECTOR_DB_PATH / "index.faiss")
    )

    with open(
        VECTOR_DB_PATH / "chunks.pkl",
        "wb"
    ) as f:

        pickle.dump(chunks, f)

    print("\nVector database created successfully!")

    print(f"Total chunks: {len(chunks)}")
    print(f"Vector dimension: {dimension}")


if __name__ == "__main__":

    print("=" * 60)
    print("SPATIAL RAG - DOCUMENT INGESTION")
    print("=" * 60)

    text = load_pdf(PDF_PATH)

    print(f"\nCharacters extracted: {len(text)}")

    chunks = create_chunks(text)

    print(f"Chunks created: {len(chunks)}")

    create_vector_database(chunks)