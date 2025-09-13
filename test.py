from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vector = embeddings.embed_query("hello world")
print("Vector length:", len(vector))
print("First 10 numbers:", vector[:10])
