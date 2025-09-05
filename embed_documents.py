import os
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from langchain_community.document_loaders import PyPDFLoader, UnstructuredWordDocumentLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.schema import Document

# When running locally to generate FAISS, you need the embedding NIM running locally
# and your NVIDIA_API_KEY exported in your shell.
# For local generation, we default to localhost.
EMBEDDING_NIM_URL_LOCAL = os.getenv("EMBEDDING_NIM_URL", "http://localhost:8000/v1")

embedding_model = NVIDIAEmbeddings(model="nvidia/llama-3.2-nv-embedqa-1b-v2",
                                     base_url=EMBEDDING_NIM_URL_LOCAL)

root_dir = os.path.dirname(os.path.abspath(__file__))
document_source_directory = os.path.join(root_dir, "my_documents")
os.makedirs(document_source_directory, exist_ok=True)
all_documents = []
pdf_file_count = 0
docx_file_count = 0
print(f"Starting document loading from: {document_source_directory}")
for dirpath, dirnames, filenames in os.walk(document_source_directory):
    print(f"\nSearching in directory: {dirpath}")
    for filename in filenames:
        filepath = os.path.join(dirpath, filename)
        loader = None
        if filename.lower().endswith('.pdf'):
            print(f"  Loading PDF: {filename}")
            loader = PyPDFLoader(filepath)
            pdf_file_count += 1
        elif filename.lower().endswith('.docx'):
            print(f"  Loading DOCX: {filename}")
            loader = UnstructuredWordDocumentLoader(filepath)
            docx_file_count += 1
        else:
            print(f"  Skipping unsupported file: {filename}")
            continue
        if loader:
            try:
                loaded_docs = loader.load()
                for doc in loaded_docs:
                    doc.metadata['source'] = filepath
                    doc.metadata['directory'] = dirpath
                all_documents.extend(loaded_docs)
                print(f"  Loaded {len(loaded_docs)} document parts from {filename}")
            except Exception as e:
                print(f"  Error loading {filename}: {e}")

if not all_documents:
    print("\nNo supported PDF or DOCX documents found. FAISS index will not be created.")
else:
    print(f"\n--- Finished Loading Documents ---")
    print(f"Total PDF files processed: {pdf_file_count}")
    print(f"Total DOCX files processed: {docx_file_count}")
    print(f"Total supported files found: {pdf_file_count + docx_file_count}")
    print(f"Total document parts (pages) loaded: {len(all_documents)} raw LangChain Document objects.")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100,
    separators=["\n\n", "\n", ".", ";", ",", " ", ""],
)
document_chunks = text_splitter.split_documents(all_documents)

vector_store = FAISS.from_documents(document_chunks, embedding=embedding_model)

# Define FAISS_INDEX_PATH for local saving
FAISS_INDEX_PATH = "faiss_index" # Keep this local for generation
os.makedirs(FAISS_INDEX_PATH, exist_ok=True) # Ensure directory exists
vector_store.save_local(FAISS_INDEX_PATH)
print(f"FAISS index saved to {FAISS_INDEX_PATH}.")