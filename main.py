import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

# Initialize Gemini embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-2"
)

# Embed a document
document = "LangChain is great framework for building applications with LLMs."

vector = embeddings.embed_query(document)

print("Embedding dimensions:", len(vector))
print("First 5 values:", vector[:5])
