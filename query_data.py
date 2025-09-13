import argparse
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.prompts import ChatPromptTemplate
from langchain_ollama import OllamaLLM  # new import

CHROMA_PATH = "chroma"

PROMPT_TEMPLATE = """
You are a helpful assistant. Use ONLY the context below to answer the question.
If the answer is not explicitly in the context, say "I don't know."

Context:
{context}

Question: {question}

Answer in one sentence:
"""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    args = parser.parse_args()
    query_text = args.query_text

    # HuggingFace embeddings (must match create_database.py)
    embedding_function = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

    # Search top 8 results
    results = db.similarity_search_with_relevance_scores(query_text, k=8)
    if not results:
        print("❌ No results found.")
        return

    # Build context
    context_text = "\n\n".join([doc.page_content for doc, _ in results])
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)

    # ✅ Use new OllamaLLM
    llm = OllamaLLM(model="mistral")
    response = llm.invoke(prompt)

    print("\n🤖 Answer:\n")
    print(response.strip())

    sources = [doc.metadata.get("source", None) for doc, _ in results]
    print(f"\n📚 Sources: {sources}")

if __name__ == "__main__":
    main()
