import time
import os
import chromadb
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from rank_bm25 import BM25Okapi
load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash-lite"

POLICY_FILE = "hr_leave_Policy.txt"
DB_DIR = "chroma_db_v2"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

chroma_client = chromadb.PersistentClient(
    path=DB_DIR
)

collection = chroma_client.get_or_create_collection(
    name="hr_leave_policy_v2",
    metadata={"hnsw:space": "cosine"}
)
bm25 = None
bm25_documents = []
bm25_ids = []

# Generate Gemini embeddings
def embed(texts):
    embeddings = []

    for text in texts:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text
        )

        embeddings.append(
            response.embeddings[0].values
        )

    return embeddings


# Recursive chunking

def recursive_chunk(text):
    separators = ["\n\n", "\n", ". ", " "]

    def split_text(content, separators):
        content = content.strip()

        if len(content) <= CHUNK_SIZE:
            return [content] if content else []

        if not separators:
            step = CHUNK_SIZE
            return [
                content[i:i + step]
                for i in range(0, len(content), step)
            ]

        separator = separators[0]
        parts = content.split(separator)

        result = []
        current = ""

        for part in parts:
            candidate = (
                current + separator + part
                if current else part
            )

            if len(candidate) <= CHUNK_SIZE:
                current = candidate
            else:
                if current:
                    result.extend(
                        split_text(current, separators[1:])
                    )

                if len(part) > CHUNK_SIZE:
                    result.extend(
                        split_text(part, separators[1:])
                    )
                    current = ""
                else:
                    current = part

        if current:
            result.extend(
                split_text(current, separators[1:])
            )

        return result

    raw_chunks = split_text(text, separators)

    chunks = []
    for i, chunk in enumerate(raw_chunks):
        if i == 0:
            chunks.append(chunk)
        else:
            overlap = raw_chunks[i - 1][-CHUNK_OVERLAP:]
            combined = overlap + " " + chunk

            chunks.append(combined[:CHUNK_SIZE])

    return chunks

    separators = ["\n\n", "\n", ". ", " "]

    chunks = []

    def split_text(content, separators):
        if len(content) <= CHUNK_SIZE:
            return [content] if content.strip() else []

        if not separators:
            return [
                content[i:i + CHUNK_SIZE]
                for i in range(
                    0,
                    len(content),
                    CHUNK_SIZE - CHUNK_OVERLAP
                )
            ]

        separator = separators[0]
        parts = content.split(separator)

        result = []
        current = ""

        for part in parts:
            candidate = (
                current + separator + part
                if current else part
            )

            if len(candidate) <= CHUNK_SIZE:
                current = candidate
            else:
                if current.strip():
                    result.extend(
                        split_text(current, separators[1:])
                    )

                current = part

        if current.strip():
            result.extend(
                split_text(current, separators[1:])
            )

        return result

    chunks = split_text(text, separators)

    final_chunks = []
    previous = ""

    for chunk in chunks:
        chunk = chunk.strip()

        if not chunk:
            continue

        if previous:
            chunk = previous[-CHUNK_OVERLAP:] + " " + chunk

        final_chunks.append(chunk)
        previous = chunk

    return final_chunks


# Index HR policy
def index_policy():
    path = Path(POLICY_FILE)

    if not path.exists():
        raise FileNotFoundError(
            "HR Leave Policy file not found!"
        )

    policy = path.read_text(encoding="utf-8")

    chunks = recursive_chunk(policy)
    print("\nChunk Analysis:")

    for i, chunk in enumerate(chunks):
        print(
        f"Chunk {i}: "
        f"{len(chunk)} characters"
    )

    embeddings = embed(chunks)

    ids = [
        f"leave_v2_{i}"
        for i in range(len(chunks))
    ]

    metadatas = [
        {
            "source": POLICY_FILE,
            "chunk_number": i + 1
        }
        for i in range(len(chunks))
    ]

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print("RAG v2 indexing completed!")
    print("Total chunks:", len(chunks))
    global bm25, bm25_documents, bm25_ids

    bm25_documents = chunks

    bm25_ids = [
    f"leave_v2_{i}"
    for i in range(len(chunks))
]

    tokenized_documents = [
    document.lower().split()
    for document in chunks
]

    bm25 = BM25Okapi(tokenized_documents)


# Retrieve relevant chunks

def retrieve(question, k=3):
    # Dense retrieval using Gemini + ChromaDB
    query_embedding = embed([question])[0]

    dense_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(k, collection.count())
    )

    dense_ids = dense_results["ids"][0]

    # Keyword retrieval using BM25
    tokenized_query = question.lower().split()

    bm25_scores = bm25.get_scores(tokenized_query)

    bm25_ranked = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:k]

    bm25_ids_ranked = [
        bm25_ids[i] for i in bm25_ranked
    ]

    # Reciprocal Rank Fusion
    rrf_scores = {}
    rrf_k = 60

    for ranking in [dense_ids, bm25_ids_ranked]:
        for rank, chunk_id in enumerate(ranking):
            rrf_scores[chunk_id] = (
                rrf_scores.get(chunk_id, 0)
                + 1 / (rrf_k + rank + 1)
            )

    # Sort by combined score
    ranked_ids = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )[:k]

    # Retrieve final documents
    final_results = collection.get(
        ids=ranked_ids,
        include=["documents", "metadatas"]
    )

    retrieved = []

    for i, chunk_id in enumerate(final_results["ids"]):
        retrieved.append({
            "id": chunk_id,
            "text": final_results["documents"][i],
            "source": final_results["metadatas"][i]["source"],
            "rrf_score": rrf_scores[chunk_id]
        })

    return retrieved

    query_embedding = embed([question])[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(k, collection.count())
    )

    retrieved = []

    for i, document in enumerate(
        results["documents"][0]
    ):
        retrieved.append({
            "id": results["ids"][0][i],
            "text": document,
            "source": results["metadatas"][0][i]["source"],
            "distance": results["distances"][0][i]
        })

    return retrieved


# Generate answer using Gemini
def answer_question(question, k=3):
    start_time = time.time()

    chunks = retrieve(question, k)

    context = "\n".join(
        f"[{item['id']}]\n{item['text']}"
        for item in chunks
    )

    prompt = f"""
You are an HR Leave Policy Assistant.

Answer using ONLY the provided policy context.

Do not invent information.
If information is unavailable, say so.
Cite the source chunk IDs.

Context:
{context}

Question:
{question}
"""

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt
    )

    latency = time.time() - start_time

    return {
        "answer": response.text,
        "context": context,
        "retrieved_chunks": chunks,
        "latency": latency
    }
    chunks = retrieve(question)

    context = "\n".join(
        f"[{item['id']}]\n{item['text']}"
        for item in chunks
    )

    prompt = f"""
You are an HR Leave Policy Assistant.

Answer using ONLY the provided policy context.

Do not invent information.
If information is unavailable, say so.
Cite the source chunk IDs.

Context:
{context}

Question:
{question}
"""

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt
    )

    return response.text


if __name__ == "__main__":
    index_policy()

    while True:
        question = input(
            "\nAsk an HR policy question (or exit): "
        ).strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        try:
            print("\nRetrieved chunks:")

            for item in retrieve(question):
                print(
        "Chunk ID:", item["id"],
        "| RRF Score:", round(item["rrf_score"], 5)
    )
            print("\nAnswer:")
            print(answer_question(question))

        except Exception as e:
            print("Error:", e)
