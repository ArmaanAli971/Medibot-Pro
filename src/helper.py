"""
helper.py — document loading, chunking, and embedding helpers.

FIX: HuggingFaceEmbeddings moved from langchain_community.embeddings
     to langchain_huggingface. Using the new package avoids the
     LangChainDeprecationWarning that appears in the original.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_huggingface import HuggingFaceEmbeddings   # ← fixed import


def load_pdf(data: str):
    """Load all PDF files from the given directory."""
    loader = DirectoryLoader(
        data,
        glob="*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
    )
    return loader.load()


def text_split(extracted_data, chunk_size: int = 800, chunk_overlap: int = 100):
    """Split documents into overlapping text chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(extracted_data)


def download_hugging_face_embeddings(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """Return a HuggingFace sentence-transformer embedding model."""
    return HuggingFaceEmbeddings(model_name=model_name)
