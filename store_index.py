"""
store_index.py — one-time script to embed the PDF and push vectors to Pinecone.

FIX: Added guard — only creates the Pinecone index if it doesn't already exist,
     preventing a crash on re-runs.
"""

import os
from dotenv import load_dotenv
from pinecone import Pinecone
from pinecone import ServerlessSpec
from langchain_pinecone import PineconeVectorStore

from src.helper import load_pdf, text_split, download_hugging_face_embeddings

load_dotenv()

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY", "")
os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY

INDEX_NAME = "medibot"
DIMENSION  = 384   # matches all-MiniLM-L6-v2 output size

# ── Load & chunk documents ───────────────────────────────────────────────────
print("Loading PDFs from Data/ …")
extracted_data = load_pdf(data="Data/")
text_chunks    = text_split(extracted_data)
print(f"  → {len(text_chunks)} chunks ready")

# ── Embeddings ────────────────────────────────────────────────────────────────
print("Downloading embeddings model …")
embeddings = download_hugging_face_embeddings()

# ── Pinecone ──────────────────────────────────────────────────────────────────
pc = Pinecone(api_key=PINECONE_API_KEY)

existing = [idx.name for idx in pc.list_indexes()]   # FIX: guard against re-creation
if INDEX_NAME not in existing:
    print(f"Creating Pinecone index '{INDEX_NAME}' …")
    pc.create_index(
        name=INDEX_NAME,
        dimension=DIMENSION,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
else:
    print(f"Index '{INDEX_NAME}' already exists — skipping creation.")

# ── Upsert vectors ────────────────────────────────────────────────────────────
print("Upserting document vectors …")
docsearch = PineconeVectorStore.from_documents(
    documents=text_chunks,
    embedding=embeddings,
    index_name=INDEX_NAME,
)
print("Done! Vector store ready.")
