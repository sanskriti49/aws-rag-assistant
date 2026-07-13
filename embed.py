import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings 
from langchain_chroma import Chroma
from ingest import get_chunks

load_dotenv()
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
persist_directory = "db"

if not os.path.exists(persist_directory):
    print("Creating new database...")
    chunks = get_chunks("data/") 
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )
else:
    print("Loading existing database...")
    vectordb = Chroma(persist_directory=persist_directory, embedding_function=embeddings)

# --- Test with a question found in the SLIDES ---
print("\n--- Testing Slide Retrieval ---")
results = vectordb.similarity_search("What are the six advantages of cloud computing?", k=3)
for r in results:
    print(f"- Found in: {os.path.basename(r.metadata.get('source', 'Unknown'))}")
    print(f"  Content: {r.page_content[:150]}...\n")