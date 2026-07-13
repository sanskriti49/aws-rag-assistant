from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, Docx2txtLoader, UnstructuredHTMLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def get_chunks(directory_path):
    #loader = DirectoryLoader(directory_path, glob="./*.pdf", loader_cls=PyPDFLoader)
    
    loaders = {
        ".pdf": PyPDFLoader,
        ".docx": Docx2txtLoader,
        ".doc": Docx2txtLoader,
        ".html": UnstructuredHTMLLoader,
        ".htm": UnstructuredHTMLLoader
    }
    docs=[]
    for ext, loader_cls in loaders.items():
        # create a loader for each file type found in the directory
        loader = DirectoryLoader(directory_path, glob=f"**/*{ext}", loader_cls=loader_cls)
        docs.extend(loader.load())

    print(f"Loaded {len(docs)} documents from {directory_path}")
    
    splitter=RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,        
        separators=["\n\n", "\n", ".", " "]  # prefer splitting at paragraph breaks
    )
    chunks=splitter.split_documents(docs)
    print(f"Got {len(chunks)} chunks")
    return chunks

# print(f"Got {len(chunks)} chunks")

# # Look at the first chunk
# print("--- FIRST CHUNK CONTENT ---")
# print(chunks[0].page_content)

# # Look at the metadata of the first chunk
# print("--- METADATA ---")
# print(chunks[0].metadata)


