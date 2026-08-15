import os
from pathlib import Path

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path("data")
CHROMA_DIR = Path("chroma_db")

COLLECTION_NAME = "supply_chain_documents"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


# ============================================================
# LOAD EMBEDDING MODEL
# ============================================================

print("\nLoading embedding model...")

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully.")


# ============================================================
# TEXT SPLITTER
# ============================================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
)


# ============================================================
# READ PDF
# ============================================================

def extract_pdf_pages(pdf_path):
    """
    Extract text page-by-page so that we can preserve
    source filename and page number metadata.
    """

    reader = PdfReader(str(pdf_path))

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        if not text:
            continue

        text = text.strip()

        if text:
            pages.append({
                "text": text,
                "page": page_number,
                "source": pdf_path.name,
            })

    return pages


# ============================================================
# MAIN INGESTION
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("SUPPLY CHAIN RAG — DOCUMENT INGESTION")
    print("=" * 60)

    # --------------------------------------------------------
    # Find PDFs
    # --------------------------------------------------------

    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    if not pdf_files:

        raise FileNotFoundError(
            "No PDF files found inside the data/ folder."
        )

    print(f"\nPDF files found: {len(pdf_files)}")

    for pdf in pdf_files:
        print(f"  ✓ {pdf.name}")

    # --------------------------------------------------------
    # Connect to persistent ChromaDB
    # --------------------------------------------------------

    print("\nConnecting to ChromaDB...")

    chroma_client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    # Remove previous collection if it exists.
    # This makes re-running ingestion clean and predictable.

    try:

        chroma_client.delete_collection(
            name=COLLECTION_NAME
        )

        print("Previous collection removed.")

    except Exception:

        print("No previous collection found.")

    # Create ONE collection for BOTH PDFs.

    collection = chroma_client.create_collection(
        name=COLLECTION_NAME
    )

    print(f"Collection created: {COLLECTION_NAME}")

    # --------------------------------------------------------
    # Extract + chunk documents
    # --------------------------------------------------------

    all_chunks = []
    all_metadatas = []

    for pdf_path in pdf_files:

        print("\n" + "-" * 60)
        print(f"Processing: {pdf_path.name}")
        print("-" * 60)

        pages = extract_pdf_pages(pdf_path)

        print(f"Pages containing text: {len(pages)}")

        document_chunk_count = 0

        for page_data in pages:

            chunks = text_splitter.split_text(
                page_data["text"]
            )

            for chunk_index, chunk in enumerate(chunks):

                all_chunks.append(chunk)

                all_metadatas.append({
                    "source": page_data["source"],
                    "page": page_data["page"],
                    "chunk": chunk_index,
                })

                document_chunk_count += 1

        print(
            f"Chunks created from this PDF: "
            f"{document_chunk_count}"
        )

    # --------------------------------------------------------
    # Validate extraction
    # --------------------------------------------------------

    if not all_chunks:

        raise ValueError(
            "No chunks were created. "
            "Check whether the PDFs contain extractable text."
        )

    print("\n" + "=" * 60)
    print("CHUNKING COMPLETE")
    print("=" * 60)

    print(f"Total chunks: {len(all_chunks)}")
    print(f"Chunk size: {CHUNK_SIZE}")
    print(f"Chunk overlap: {CHUNK_OVERLAP}")

    # --------------------------------------------------------
    # Generate embeddings
    # --------------------------------------------------------

    print("\nGenerating local embeddings...")
    print("This may take a little while on the first run.\n")

    embeddings = embedding_model.encode(
        all_chunks,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    embeddings = embeddings.tolist()

    print("\nEmbeddings generated successfully.")

    # --------------------------------------------------------
    # Store in ChromaDB
    # --------------------------------------------------------

    print("\nStoring chunks in ChromaDB...")

    ids = [
        f"chunk_{index}"
        for index in range(len(all_chunks))
    ]

    collection.add(
        ids=ids,
        documents=all_chunks,
        embeddings=embeddings,
        metadatas=all_metadatas,
    )

    # --------------------------------------------------------
    # Final verification
    # --------------------------------------------------------

    stored_count = collection.count()

    print("\n" + "=" * 60)
    print("INGESTION COMPLETE")
    print("=" * 60)

    print(f"PDF files indexed : {len(pdf_files)}")
    print(f"Chunks generated  : {len(all_chunks)}")
    print(f"Chunks in Chroma  : {stored_count}")
    print(f"Chroma directory  : {CHROMA_DIR}")
    print(f"Collection name   : {COLLECTION_NAME}")

    print("\nDocuments indexed:")

    for pdf_path in pdf_files:

        count = sum(
            1
            for metadata in all_metadatas
            if metadata["source"] == pdf_path.name
        )

        print(f"  ✓ {pdf_path.name}")
        print(f"    Chunks: {count}")

    print("\nPersistent ChromaDB is ready.")
    print("=" * 60)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()