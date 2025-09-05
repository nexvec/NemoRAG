import os
from typing import List, Dict, Union, Optional

from rag_utils import print_rag_sources
from langchain_core.prompts import ChatPromptTemplate
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings, NVIDIARerank, ChatNVIDIA
from langchain.retrievers import ContextualCompressionRetriever
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS


# NVIDIA_API_KEY is handled by the Kubernetes Secret mounted as an environment variable by the Deployment.
# No need to explicitly call os.environ.get("NVIDIA_API_KEY") here, it's used by LangChain internally.


# Use environment variables for NIM base URLs
# These will be set by the rag-app Deployment in Kubernetes
EMBEDDING_NIM_URL = os.getenv("EMBEDDING_NIM_URL")
RERANK_NIM_URL = os.getenv("RERANK_NIM_URL")
LLM_NIM_URL = os.getenv("LLM_NIM_URL", "http://172.17.0.1:8000/v1")


llm = ChatNVIDIA(model="meta/llama-3.1-8b-instruct", base_url=LLM_NIM_URL)

if not EMBEDDING_NIM_URL:
    raise ValueError("EMBEDDING_NIM_URL environment variable is not set.")
if not RERANK_NIM_URL:
    raise ValueError("RERANK_NIM_URL environment variable is not set.")

embedding_model = NVIDIAEmbeddings(model="nvidia/llama-3.2-nv-embedqa-1b-v2",
                                     base_url=EMBEDDING_NIM_URL)
# Note: Ensure the rerank NIM is actually listening on port 8001 if your deployment defines it as such.
# The Kubernetes service will route to the correct targetPort.
compressor = NVIDIARerank(model="nvidia/llama-3.2-nv-rerankqa-1b-v2",
                           base_url=RERANK_NIM_URL)

# Use environment variable for FAISS index path
FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "/app/faiss_index") # Default mount path in container
if os.path.exists(FAISS_INDEX_PATH):
    print(f"Loading FAISS index from {FAISS_INDEX_PATH}...")
    vector_store = FAISS.load_local(FAISS_INDEX_PATH, embedding_model, allow_dangerous_deserialization=True)
    print("FAISS index loaded successfully.")
else:
    print(f"Error: FAISS index not found at {FAISS_INDEX_PATH}. Please ensure it's mounted correctly.")
    exit(1) # Exit if index is not found

retriever = vector_store.as_retriever(search_kwargs={"k": 10})

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=retriever
)
query = "How should I reset my MYSQL password?"
prompt = ChatPromptTemplate.from_messages([
    ("system",
        "You are a helpful and friendly AI!"
        "Answer the user's question only using the provided context."
        "Be concise and precise"
        "Say you don't know if you don't have this information."
        "\n\nQuestion: {question}\n\nContext: {context}"
    ),
    ("user", "{question}")
])

chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=compression_retriever,
    return_source_documents=True,
    chain_type_kwargs={"prompt": prompt}
)

while True: # Loop to allow continuous querying
    query = input("\nEnter your question (type 'exit' to quit): ")
    if query.lower() == 'exit':
        break
    if not query.strip(): # Handle empty input
        print("Please enter a question.")
        continue

    print(f"\nProcessing query: '{query}'")
    response = chain.invoke(query)

    print("Query:", response['query'])
    print("Answer:", response['result'])

    print_rag_sources(response, max_sources_to_display=3, chunk_char_limit=100)