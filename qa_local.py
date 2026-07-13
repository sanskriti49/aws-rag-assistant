import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

load_dotenv()

print("Loading embedding model...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vectordb = Chroma(
    persist_directory="db",
    embedding_function=embeddings
)

print("Loading LLM...")
# llm = OllamaLLM(model="llama3.1:8b")
# llm = OllamaLLM(model="gemma3:4b")

llm = OllamaLLM(model="phi3.5")
 
prompt = ChatPromptTemplate.from_template(
    """You are an AWS Cloud Practitioner exam assistant. 
    Provide a concise answer based ONLY on the context. 
    If the answer is not in the context, state that clearly.
    
    Format:
    - Bold key AWS services.
    - Use bullet points for features.
    - End with a one-sentence summary.

    Context:
    {context}

    Question: {input}

    Answer:"""
)

document_chain = create_stuff_documents_chain(llm, prompt)

retriever = vectordb.as_retriever(search_kwargs={"k": 3})

qa_chain = create_retrieval_chain(retriever, document_chain)

# Test
questions = [
    "When to use RDS and DynamoDB?",
    "Based on the context regarding IAM, create a difficult multiple-choice question with 4 options and explain why the correct answer is right.",
    "What does the material say about Azure Blob Storage?"
]

# Updated loop to show sources clearly
for q in questions:
    result = qa_chain.invoke({"input": q})
    print(f"\nA: {result['answer']}")
    
    # Create a list of unique source strings (File Name + Page Number)
    source_info = []
    for doc in result['context']:
        file_name = os.path.basename(doc.metadata.get('source', 'Unknown'))
        page_num = doc.metadata.get('page', 'Unknown')
        source_info.append(f"{file_name} (Page: {page_num})")
    
    # Use set() to remove duplicates if multiple chunks come from the same page
    unique_sources = list(set(source_info))
    
    print(f"📄VERIFIED SOURCES: {', '.join(unique_sources)}")
    print("-" * 30)