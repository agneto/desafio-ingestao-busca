import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector

load_dotenv()

PDF_PATH = os.getenv("PDF_PATH")

def ingest_pdf():

    for k in ("PGVECTOR_URL", "PG_VECTOR_COLLECTION_NAME", "GOOGLE_EMBEDDING_MODEL"):
        if not os.getenv(k):
            raise RuntimeError(f"Environment variable {k} is not set")

    if not PDF_PATH or not os.path.exists(PDF_PATH):
        raise FileNotFoundError("PDF_PATH is not set or the file does not exist.")

    pdf_path = Path(PDF_PATH)

    loader = PyPDFLoader(str(pdf_path))
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    splits = splitter.split_documents(docs)
    if not splits:
        raise SystemExit(0)
    
    enriched = []
    for d in splits:
        enriched.append(
            Document(
                page_content=d.page_content,
                metadata={
                    **{k: v for k, v in d.metadata.items() if v not in ("", None)},
                    "source": pdf_path.name
                }
            )
        )

    ids = [
        f"{pdf_path.stem}-{i}"
        for i in range(len(enriched))
    ]

    embeddings = GoogleGenerativeAIEmbeddings(
        model=os.getenv("GOOGLE_EMBEDDING_MODEL")
    )

    store = PGVector(
        embeddings=embeddings,
        collection_name=os.getenv("PG_VECTOR_COLLECTION_NAME"),
        connection=os.getenv("PGVECTOR_URL"),
        use_jsonb=True,
    )

    store.add_documents(documents=enriched, ids=ids)
    #print(f"Chunks: {len(enriched)}")

    print("Conectando ao banco...")

    from sqlalchemy import text
    from sqlalchemy import create_engine

    engine = create_engine(os.getenv("PGVECTOR_URL"))

    with engine.connect() as conn:
        result = conn.execute(
            text("SELECT COUNT(*) FROM langchain_pg_embedding")
        )
        print("Total no banco:", result.scalar())


if __name__ == "__main__":
    ingest_pdf()