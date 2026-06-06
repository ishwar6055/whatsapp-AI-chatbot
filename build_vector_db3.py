from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader

# Swayam prabha PDF 1
loader1 = PyPDFLoader(
    r"C:\Users\Dell\Desktop\AI try2\SWAYAM_PRABHA_Combined_Final.pdf"
)

# Programming in c PDF 2
loader2 = PyPDFLoader(
    r"C:\Users\Dell\Desktop\AI try2\DECAP010_PROGRAMMING_IN_C.pdf"
)

# LOAD DOCUMENTS
documents1 = loader1.load()
documents2 = loader2.load()

print("SWAYAM pages:", len(documents1))
print("C book pages:", len(documents2))
# COMBINE DOCUMENTS
documents = documents1 + documents2

print("Total pages:", len(documents))

# SPLITTER
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,
    chunk_overlap=150,
    separators=[
        "\n\n",
        "\n",
        "int ",
        "void ",
        ". ",
        " "
    ]
)

texts = splitter.split_documents(documents)

print("Total chunks:", len(texts))

# EMBEDDINGS
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# VECTOR DB
vector_db = FAISS.from_documents(
    texts,
    embeddings
)

# SAVE
vector_db.save_local("vector_store")

print("Combined vector database created successfully")




# py build_vector_db3.py