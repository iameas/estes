from sentence_transformers import SentenceTransformer
import chromadb
model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.Client()
collection = client.get_collection("estes_rag")

def ask_medical_question(question, top_k=3):

    query_embedding = model.encode([question]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k
    )

    return results["documents"][0]

if __name__ == "__main__":

    question = "What are the symptoms of breast cancer?"

    results = ask_medical_question(question)

    print("\nTop Retrieved Knowledge:\n")

    for i, r in enumerate(results):
        print(f"\n--- Chunk {i+1} ---\n")
        print(r[:500])