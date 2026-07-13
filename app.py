import os
import logging
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
logging.getLogger("transformers").setLevel(logging.ERROR)

import streamlit as st
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain_cohere import CohereRerank
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.chains import create_retrieval_chain, create_history_aware_retriever
from langchain_classic.chains.combine_documents import create_stuff_documents_chain


# ------------------ CONFIG ------------------
st.set_page_config(page_title="AWS RAG Assistant", page_icon="☁️")
st.title("☁️ AWS Exam RAG Assistant")
st.info("Ask questions based on the given files and I'll answer. I also remember our convo history too!! :)")

# ------------------ LOAD ------------------
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

@st.cache_resource
def load_pipeline():
    load_dotenv()
    embeddings = get_embeddings()
    
    vectordb = Chroma(
        persist_directory="db",
        embedding_function=embeddings
    )
    llm = OllamaLLM(model="phi3.5", num_predict=256)
    # 1. HISTORY-AWARE RETRIEVER LOGIC
    # This turns "What are its benefits?" into "What are the benefits of S3?"
    contextualize_q_system_prompt = (
        "Given a chat history and the latest user question "
        "which might reference context in the chat history, "
        "formulate a standalone question which can be understood "
        "without the chat history. Do NOT answer the question, "
        "just reformulate it if needed and otherwise return it as is."
    )
    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
  #  base_retriever = vectordb.as_retriever(search_kwargs={"k": 5})
    base_retriever = vectordb.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 5,
            "fetch_k": 20
        }
    )
    
    compressor = CohereRerank(model="rerank-english-v3.0", user_agent="aws-study-app")
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor, 
        base_retriever=base_retriever
    )
    history_aware_retriever = create_history_aware_retriever(
        llm,
        compression_retriever,
        contextualize_q_prompt
    )
    
    # 2. QA CHAIN LOGIC
    qa_system_prompt = (
        "You are an AWS Cloud Practitioner exam assistant. "
        "The retrieved context may contain practice exam questions and multiple-choice options"

        "Do NOT treat all answer choices as facts."

        "If a question contains a marked correct answer, use only the correct answer and explanation."

        "Ignore incorrect options."

        "Answer concisely and factually using the provided context."
        "If the answer is not in the context, say that you don't know. "
        "\n\n"
        "{context}"
    )
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    # prompt = ChatPromptTemplate.from_template(
    #     """You are an AWS Cloud Practitioner exam assistant.
    #     Use ONLY the following context to answer. 
    #     If not found, say it's not in the material.

    #     Context:
    #     {context}

    #     Question: {input}

    #     Answer:"""
    # )

    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    
    return create_retrieval_chain(history_aware_retriever, question_answer_chain)

qa_chain = load_pipeline()

# ------------------ CHAT HISTORY ------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
    
with st.sidebar:
    st.header("Settings")
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()    

# Display chat history from session state on rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])       
            
# ------------------ CHAT INPUT ------------------
if query := st.chat_input("Ask about AWS..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        # 1. Create a placeholder for the text
        response_placeholder = st.empty()
        full_response = ""
        
        with st.spinner("Searching documents..."):
            try:
                # Format history for LangChain
                chat_history = []
                for msg in st.session_state.messages[:-1]: # exclude the current query
                    role = "human" if msg["role"] == "user" else "ai"
                    chat_history.append((role, msg["content"]))
                    
                result = qa_chain.invoke({
                    "input": query,
                    "chat_history":chat_history}
                )
                answer = result["answer"]
                
                with st.expander("Retrieved Context"):
                    for i, doc in enumerate(result["context"], start=1):
                        st.markdown(f"### Chunk {i}")

                        fname = os.path.basename(
                            doc.metadata.get("source", "Unknown")
                        )

                        page = doc.metadata.get("page", "?")

                        st.caption(f"{fname} | Page {page}")

                        st.write(doc.page_content[:500])

                # 3. Build sources
                source_list = []
                for doc in result["context"]:
                    fname = os.path.basename(doc.metadata.get("source", "Unknown"))
                    pnum = doc.metadata.get("page", "?")
                    source_list.append(f"{fname} (Page {pnum})")
                unique_sources = ", ".join(list(set(source_list)))

                # 4. Final formatted text
                full_content = f"{answer}\n\n**📄Sources:** {unique_sources}"
                
                # 5. Display the result
                response_placeholder.markdown(full_content)
                
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": full_content
                })

            except Exception as e:
                st.error(f"Error: {e}")