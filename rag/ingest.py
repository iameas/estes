from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb

def load_pdf_text(path):
    reader = PdfReader(path)
    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    return text

def chunk_text(text, chunk_size=1000, overlap=150):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap

    return chunks

model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.Client()
collection = client.create_collection("estes_rag")

pdf_paths = [
    "rag/documents/nccn_breast_guidelines.pdf",
    "rag/documents/acs_breast_cancer.pdf"
]

doc_id = 0

for path in pdf_paths:

    print(f"Loading: {path}")

    text = load_pdf_text(path)
    chunks = chunk_text(text)

    embeddings = model.encode(chunks)

    for i, chunk in enumerate(chunks):

        collection.add(
            ids=[f"doc_{doc_id}"],
            embeddings=[embeddings[i].tolist()],
            documents=[chunk]
        )

        doc_id += 1

print("RAG ingestion complete")