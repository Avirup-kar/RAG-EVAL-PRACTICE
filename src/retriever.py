
import os
import re
import glob
import time
import hashlib

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai._common import GoogleGenerativeAIError
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

load_dotenv()

DATA_DIR = "data"
DB_DIR = "chroma_store"
COLLECTION_NAME = "transcripts"

BATCH_SIZE = 40
MAX_RETRIES = 4


# 1. LOAD ---- read each transcript, remove VTT timestamps
def load_transcripts():

    docs = []

    for path in glob.glob(f"{DATA_DIR}/*.vtt"):

        lines = []

        with open(path, encoding="utf-8") as file:

            for line in file:

                line = line.strip()

                if not line or line == "WEBVTT" or "-->" in line:
                    continue

                lines.append(line)

        text = " ".join(lines)

        match = re.search(r"Session[ _]*(\d+)", path)

        if not match:
            print(f"Skipping file: {path}")
            continue

        session = match.group(1)

        docs.append(
            Document(
                page_content=text,
                metadata={"session": session}
            )
        )

    return docs


# 2. EMBEDDINGS ---- initialize Gemini
def get_embeddings():

    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-2"
    )


# 3. BUILD ---- split, embed in batches, save to ChromaDB
def load_store():

    embeddings = get_embeddings()

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=DB_DIR,
        embedding_function=embeddings
    )

    # Avoid embedding the same documents again
    if vectorstore._collection.count() > 0:

        print("Existing vector store found. Skipping ingestion.")

        return vectorstore

    print("Loading transcripts...")

    docs = load_transcripts()

    if not docs:
        raise ValueError("No VTT transcript files found in data/")

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    ).split_documents(docs)

    print(f"Total chunks: {len(chunks)}")

    # Process chunks in smaller batches
    for i in range(0, len(chunks), BATCH_SIZE):

        batch = chunks[i:i + BATCH_SIZE]

        # Stable IDs prevent duplicate chunks on reruns
        ids = [
            hashlib.sha256(
                f"{doc.metadata['session']}:{i + j}:{doc.page_content}".encode("utf-8")
            ).hexdigest()
            for j, doc in enumerate(batch)
        ]

        for attempt in range(MAX_RETRIES):

            try:

                vectorstore.add_documents(
                    documents=batch,
                    ids=ids
                )

                print(
                    f"Embedded {min(i + len(batch), len(chunks))}"
                    f"/{len(chunks)} chunks"
                )

                break

            except GoogleGenerativeAIError as e:

                if "429" not in str(e) and "RESOURCE_EXHAUSTED" not in str(e):
                    raise

                if attempt == MAX_RETRIES - 1:
                    raise

                wait_time = 40 * (2 ** attempt)

                print(
                    f"Rate limit reached. "
                    f"Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)

        # Pause between batches
        if i + BATCH_SIZE < len(chunks):
            time.sleep(40)

    print("Vector store created successfully!")

    return vectorstore


# 4. RETRIEVER
def build_retriever():
    return load_store().as_retriever(
        search_kwargs={"k": 5}
    )


# 5. TEST ---- python src/retriever.py
if __name__ == "__main__":
    retriever = build_retriever()

    results = retriever.invoke(
        "First explain what is MMLU and why it is useful for evaluating LLMs. Then recommend the best gaming laptop I can buy under ₹1 lakh."
    )

    for r in results:

        print(
            f"[Session {r.metadata['session']}] "
            f"{r.page_content}...\n"
        )
