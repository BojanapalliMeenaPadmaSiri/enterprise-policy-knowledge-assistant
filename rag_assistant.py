from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import google.generativeai as genai

# ==========================
# Gemini API Configuration
# ==========================

genai.configure(api_key="your_api_key")

model = genai.GenerativeModel("gemini-2.5-flash")

# ==========================
# Load Enterprise Documents
# ==========================

with open("policies.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Split document into chunks
chunks = text.split("\n\n")

# ==========================
# Generate Embeddings
# ==========================

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = embedding_model.encode(chunks)

# ==========================
# Create FAISS Vector DB
# ==========================

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(np.array(embeddings))

# ==========================
# Chatbot
# ==========================

print("=" * 60)
print(" Enterprise Policy Knowledge Assistant (RAG)")
print(" Type 'exit' to quit")
print("=" * 60)

while True:

    query = input("\nEmployee: ")

    if query.lower() == "exit":
        print("\nAssistant: Thank you.")
        break

    # Query Embedding
    query_embedding = embedding_model.encode([query])

    # Retrieve Most Relevant Chunk
    D, I = index.search(np.array(query_embedding), k=1)

    retrieved_chunk = chunks[I[0][0]]

    # RAG Prompt
    prompt = f"""
You are an HR assistant.

Answer in exactly 3 bullet points.

Policy:
{retrieved_chunk}

Question:
{query}
"""

    try:

        response = model.generate_content(prompt)

        print("\nAssistant:")
        print(response.text)

    except Exception as e:

        print("\nError:", e)