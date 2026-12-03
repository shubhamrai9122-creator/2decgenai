"""Build a Chroma vector index from PDF documents using Gemini embeddings."""

import argparse
import os
import shutil
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from rag_app import load_pdfs
from split import split_documents


DEFAULT_PDF_SOURCE = Path("sample.pdf")
DEFAULT_CHROMA_DIR = Path("chroma_db")


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Create the Gemini embedding model from environment configuration."""
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        raise SystemExit(
            "Missing API key. Add GOOGLE_API_KEY=your_key to a .env file "
            "or run: export GOOGLE_API_KEY='your_key'"
        )

    model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    return GoogleGenerativeAIEmbeddings(model=model, api_key=api_key)


def build_index(
    source: Path,
    chroma_dir: Path,
    embeddings: GoogleGenerativeAIEmbeddings,
    rebuild: bool = False,
) -> Chroma:
    """Load or rebuild a Chroma index for a PDF file or directory."""
    if rebuild and chroma_dir.exists():
        shutil.rmtree(chroma_dir)

    if chroma_dir.exists() and not rebuild:
        vectorstore = Chroma(
            persist_directory=str(chroma_dir),
            embedding_function=embeddings,
        )
        if vectorstore._collection.count() > 0:
            print(
                f"Loaded existing index ({vectorstore._collection.count()} chunks) "
                f"from {chroma_dir}"
            )
            return vectorstore

    documents = load_pdfs(source)
    chunks = split_documents(documents)
    print(f"Embedding {len(chunks)} chunks from {source}...")

    vectorstore = Chroma(
        persist_directory=str(chroma_dir),
        embedding_function=embeddings,
    )

    batch_size = 20
    max_retries = 5
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        for attempt in range(1, max_retries + 1):
            try:
                vectorstore.add_documents(batch)
                break
            except Exception as exc:
                is_rate_limit = "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc)
                if not is_rate_limit or attempt == max_retries:
                    raise
                print(
                    f"Rate limit reached (attempt {attempt}/{max_retries}); "
                    "waiting 62 seconds..."
                )
                time.sleep(62)

        completed = min(start + batch_size, len(chunks))
        print(f"Embedded {completed}/{len(chunks)} chunks.")

    return vectorstore


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a Chroma vector index from PDF documents."
    )
    parser.add_argument(
        "source",
        nargs="?",
        default=str(DEFAULT_PDF_SOURCE),
        help="PDF file or directory (default: sample.pdf)",
    )
    parser.add_argument(
        "--chroma-dir",
        default=str(DEFAULT_CHROMA_DIR),
        help="Directory for the Chroma index (default: chroma_db)",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete the existing index and rebuild it",
    )
    args = parser.parse_args()

    build_index(
        source=Path(args.source),
        chroma_dir=Path(args.chroma_dir),
        embeddings=get_embeddings(),
        rebuild=args.rebuild,
    )
    print("Done.")


if __name__ == "__main__":
    main()