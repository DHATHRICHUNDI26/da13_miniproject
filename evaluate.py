
import os
import time
import chromadb
import pandas as pd

from dotenv import load_dotenv
from google import genai
from rank_bm25 import BM25Okapi

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash-lite"

# Prices in USD per 1 million tokens.
# Fill these using the current Gemini API pricing for your models.
EMBEDDING_INPUT_PRICE = None
GENERATION_INPUT_PRICE = None
GENERATION_OUTPUT_PRICE = None


# Initialize V1 collection
chroma_client_v1 = chromadb.PersistentClient(
    path="chroma_db"
)

collection_v1 = chroma_client_v1.get_collection(
    name="hr_leave_policy"
)


# Initialize V2 collection
chroma_client_v2 = chromadb.PersistentClient(
    path="chroma_db_v2"
)

collection_v2 = chroma_client_v2.get_collection(
    name="hr_leave_policy_v2"
)


# Prepare V2 BM25 index
v2_data = collection_v2.get(
    include=["documents"]
)

if not v2_data["ids"]:
    raise ValueError("V2 collection is empty. Index V2 first.")

v2_documents = v2_data["documents"]
v2_ids = v2_data["ids"]

tokenized_documents = [
    document.lower().split()
    for document in v2_documents
]

bm25 = BM25Okapi(tokenized_documents)


# Generate query embedding
def embed_query(question):

    start = time.perf_counter()

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=question
    )

    latency = time.perf_counter() - start

    usage = getattr(response, "usage_metadata", None)

    embedding_tokens = (
        getattr(usage, "prompt_token_count", None)
        if usage else None
    )

    return (
        response.embeddings[0].values,
        latency,
        embedding_tokens
    )


# V1: Dense retrieval
def retrieve_v1(query_embedding, k):

    count = collection_v1.count()

    if count == 0:
        raise ValueError("V1 collection is empty.")

    results = collection_v1.query(
        query_embeddings=[query_embedding],
        n_results=min(k, count)
    )

    return results["ids"][0]


# V2: Hybrid retrieval using Dense + BM25 + RRF
def retrieve_v2(question, query_embedding, k):

    count = collection_v2.count()

    if count == 0:
        raise ValueError("V2 collection is empty.")

    dense_results = collection_v2.query(
        query_embeddings=[query_embedding],
        n_results=min(k, count)
    )

    dense_ids = dense_results["ids"][0]

    tokenized_query = question.lower().split()

    bm25_scores = bm25.get_scores(tokenized_query)

    bm25_ranked = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:k]

    bm25_ids_ranked = [
        v2_ids[i] for i in bm25_ranked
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

    ranked_ids = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )

    return ranked_ids[:k]


# Calculate Hit Rate and MRR
def calculate_metrics(retrieved_ids, relevant_ids):

    for rank, chunk_id in enumerate(retrieved_ids):

        if chunk_id in relevant_ids:
            return 1, 1 / (rank + 1)

    return 0, 0


# Generate answer using retrieved context

from google.genai import errors

def generate_answer(question, retrieved_ids, collection):

    result = collection.get(
        ids=retrieved_ids,
        include=["documents"]
    )

    document_map = dict(
        zip(result["ids"], result["documents"])
    )

    context = "\n\n".join(
        document_map[chunk_id]
        for chunk_id in retrieved_ids
        if chunk_id in document_map
    )

    prompt = f"""
    Answer the question using only the context below.
    If the answer is not available in the context,
    say that the information is not available.

    Context:
    {context}

    Question:
    {question}
    """

    for attempt in range(3):

        try:
            start = time.perf_counter()

            response = client.models.generate_content(
                model=GENERATION_MODEL,
                contents=prompt
            )

            latency = time.perf_counter() - start

            usage = getattr(response, "usage_metadata", None)

            input_tokens = (
                getattr(usage, "prompt_token_count", None)
                if usage else None
            )

            output_tokens = (
                getattr(usage, "candidates_token_count", None)
                if usage else None
            )

            return (
                response.text,
                latency,
                input_tokens,
                output_tokens
            )

        except errors.ClientError as e:

            if e.code == 429:
                wait_time = 65 * (attempt + 1)
                print(f"Rate limit reached. Waiting {wait_time}s...")
                time.sleep(wait_time)
            else:
                raise

    raise RuntimeError("Gemini generation failed after retries.")


    result = collection.get(
        ids=retrieved_ids,
        include=["documents"]
    )

    document_map = dict(
        zip(result["ids"], result["documents"])
    )

    context = "\n\n".join(
        document_map[chunk_id]
        for chunk_id in retrieved_ids
        if chunk_id in document_map
    )

    prompt = f"""
Answer the question using only the context below.
If the answer is not available in the context,
say that the information is not available.

Context:
{context}

Question:
{question}
"""

    start = time.perf_counter()

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt
    )

    latency = time.perf_counter() - start

    usage = getattr(response, "usage_metadata", None)

    input_tokens = (
        getattr(usage, "prompt_token_count", None)
        if usage else None
    )

    output_tokens = (
        getattr(usage, "candidates_token_count", None)
        if usage else None
    )

    return (
        response.text,
        latency,
        input_tokens,
        output_tokens
    )


# Read evaluation datasets
datasets = {
    "V1": "labelled_v1.csv",
    "V2": "labelled.csv"
}

summary = []
details = []
latency_records = []
cost_records = []


# Evaluation
for version, filename in datasets.items():

    df = pd.read_csv(filename)

    answerable_df = df[
        df["answerable"].astype(str).str.lower() == "true"
    ]

    unanswerable_count = len(df) - len(answerable_df)

    print(f"\nEvaluating RAG {version}")
    print("Answerable questions:", len(answerable_df))
    print("Unanswerable questions:", unanswerable_count)

    if version == "V1":
        active_collection = collection_v1
        actual_ids = set(collection_v1.get()["ids"])
    else:
        active_collection = collection_v2
        actual_ids = set(v2_ids)

    for _, row in answerable_df.iterrows():

        question = row["question"]

        relevant_ids = {
            chunk_id.strip()
            for chunk_id in str(row["relevant_chunk_ids"]).split("|")
            if chunk_id.strip()
            and chunk_id.strip().lower() != "nan"
        }

        missing_ids = relevant_ids - actual_ids

        if missing_ids:
            print(
                f"WARNING: {row['question_id']} "
                f"has missing relevant IDs: {missing_ids}"
            )

        # Measure embedding latency
        query_embedding, embedding_latency, embedding_tokens = (
            embed_query(question)
        )

        latency_records.append({
            "version": version,
            "question_id": row["question_id"],
            "embedding_latency": embedding_latency
        })

        generation_ids = []

        # Evaluate K=3 and K=5
        for k in [3, 5]:

            start = time.perf_counter()

            if version == "V1":
                retrieved_ids = retrieve_v1(
                    query_embedding, k
                )
            else:
                retrieved_ids = retrieve_v2(
                    question, query_embedding, k
                )

            retrieval_latency = time.perf_counter() - start

            hit, reciprocal_rank = calculate_metrics(
                retrieved_ids, relevant_ids
            )

            details.append({
                "version": version,
                "question_id": row["question_id"],
                "k": k,
                "retrieved_ids": "|".join(retrieved_ids),
                "relevant_ids": "|".join(sorted(relevant_ids)),
                "hit": hit,
                "reciprocal_rank": reciprocal_rank
            })

            latency_records.append({
                "version": version,
                "question_id": row["question_id"],
                "k": k,
                "retrieval_latency": retrieval_latency
            })

            if k == 3:
                generation_ids = retrieved_ids

        # Generate one answer per question using K=3
        answer, generation_latency, input_tokens, output_tokens = (
            generate_answer(
                question,
                generation_ids,
                active_collection
            )
        )

        cost_records.append({
            "version": version,
            "question_id": row["question_id"],
            "embedding_tokens": embedding_tokens,
            "generation_input_tokens": input_tokens,
            "generation_output_tokens": output_tokens,
            "generation_latency": generation_latency
        })

        time.sleep(0.2)

    # Calculate Hit Rate and MRR
    version_details = [
        item for item in details
        if item["version"] == version
    ]

    for k in [3, 5]:

        k_results = [
            item for item in version_details
            if item["k"] == k
        ]

        total = len(k_results)

        hit_rate = sum(
            item["hit"] for item in k_results
        ) / total

        mrr = sum(
            item["reciprocal_rank"] for item in k_results
        ) / total

        summary.append({
            "Version": version,
            "K": k,
            "Hit Rate": round(hit_rate, 4),
            "MRR": round(mrr, 4),
            "Answerable Questions": total,
            "Unanswerable Questions": unanswerable_count
        })


# Convert results into DataFrames
summary_df = pd.DataFrame(summary)
details_df = pd.DataFrame(details)
latency_df = pd.DataFrame(latency_records)
cost_df = pd.DataFrame(cost_records)


# Calculate performance and cost comparison
performance_summary = []

for version in ["V1", "V2"]:

    version_latency = latency_df[
        latency_df["version"] == version
    ]

    version_cost = cost_df[
        cost_df["version"] == version
    ]

    # One embedding per question
    embedding_times = version_latency[
        version_latency["embedding_latency"].notna()
    ]["embedding_latency"]

    # Retrieval latency at K=3
    retrieval_times = version_latency[
        version_latency["k"] == 3
    ]["retrieval_latency"]

    generation_times = version_cost[
        "generation_latency"
    ]

    # Token usage
    embedding_tokens = pd.to_numeric(
        version_cost["embedding_tokens"],
        errors="coerce"
    )

    input_tokens = pd.to_numeric(
        version_cost["generation_input_tokens"],
        errors="coerce"
    )

    output_tokens = pd.to_numeric(
        version_cost["generation_output_tokens"],
        errors="coerce"
    )

    # Calculate embedding cost only when usage and price are available
    if (
        EMBEDDING_INPUT_PRICE is not None
        and embedding_tokens.notna().all()
    ):
        embedding_cost = (
            embedding_tokens.sum()
            * EMBEDDING_INPUT_PRICE / 1_000_000
        )
    else:
        embedding_cost = None

    # Calculate generation cost only when usage and prices are available
    if (
        GENERATION_INPUT_PRICE is not None
        and GENERATION_OUTPUT_PRICE is not None
        and input_tokens.notna().all()
        and output_tokens.notna().all()
    ):
        generation_cost = (
            input_tokens.sum()
            * GENERATION_INPUT_PRICE / 1_000_000
            + output_tokens.sum()
            * GENERATION_OUTPUT_PRICE / 1_000_000
        )
    else:
        generation_cost = None

    total_cost = (
        embedding_cost + generation_cost
        if embedding_cost is not None
        and generation_cost is not None
        else None
    )

    performance_summary.append({

        "Version": version,

        "Average Embedding Latency (s)":
            embedding_times.mean(),

        "Average Retrieval Latency (s)":
            retrieval_times.mean(),

        "P95 Retrieval Latency (s)":
            retrieval_times.quantile(0.95),

        "Average Generation Latency (s)":
            generation_times.mean(),

        "P95 Generation Latency (s)":
            generation_times.quantile(0.95),

        "Average End-to-End Latency (s)":
            (
                embedding_times.mean()
                + retrieval_times.mean()
                + generation_times.mean()
            ),

        "Embedding Tokens":
            embedding_tokens.sum(min_count=1),

        "Generation Input Tokens":
            input_tokens.sum(min_count=1),

        "Generation Output Tokens":
            output_tokens.sum(min_count=1),

        "Embedding Cost (USD)": embedding_cost,

        "Generation Cost (USD)": generation_cost,

        "Total API Cost (USD)": total_cost,

        "Cost Per Query (USD)":
            total_cost / len(version_cost)
            if total_cost is not None else None
    })


performance_df = pd.DataFrame(performance_summary)


# Save all evaluation results
summary_df.to_csv(
    "retrieval_comparison.csv",
    index=False
)

details_df.to_csv(
    "retrieval_details.csv",
    index=False
)

latency_df.to_csv(
    "latency_details.csv",
    index=False
)

cost_df.to_csv(
    "cost_details.csv",
    index=False
)

performance_df.to_csv(
    "performance_cost_comparison.csv",
    index=False
)


print("\nEvaluation completed!")

print("\nRetrieval Results:")
print(summary_df.to_string(index=False))

print("\nPerformance and Cost Results:")
print(performance_df.to_string(index=False))

print("\nFiles saved:")
print("1. retrieval_comparison.csv")
print("2. retrieval_details.csv")
print("3. latency_details.csv")
print("4. cost_details.csv")
print("5. performance_cost_comparison.csv")
