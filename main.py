import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

# Initialize Gemini embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

# Embed a document
document = "LangChain"

vector = embeddings.embed_query(document)

print("Embedding dimensions:", len(vector))
print("First 5 values:", vector[:5])
