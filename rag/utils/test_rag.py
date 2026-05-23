from langchain_community.document_loaders import PyPDFLoader
from sentence_transformers import SentenceTransformer
import chromadb

print("RAG Environment Ready!")


# Langchain_community is no longer maintained so i had to change.
# Note: This test file is not valid as at the time of this development.