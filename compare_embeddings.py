from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity

def main():
    # Use HuggingFace embeddings (same as your RAG pipeline)
    embedding_function = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

    # Example: single word vector
    vector = embedding_function.embed_query("apple")
    print(f"✅ Vector length: {len(vector)}")
    print("🔢 First 10 numbers:", vector[:10])

    # Compare two words
    pairs = [("apple", "iphone"), ("alice", "rabbit"), ("book", "banana")]

    for w1, w2 in pairs:
        v1 = embedding_function.embed_query(w1)
        v2 = embedding_function.embed_query(w2)

        sim = cosine_similarity([v1], [v2])[0][0]
        print(f"\n🔍 Cosine similarity → '{w1}' vs '{w2}': {sim:.4f}")

        if sim > 0.7:
            print("   → High similarity ✅")
        elif sim > 0.4:
            print("   → Moderate similarity 🤔")
        else:
            print("   → Low similarity ❌")

if __name__ == "__main__":
    main()
