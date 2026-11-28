import ragv1

results = ragv1.collection.get(
    include=["documents", "metadatas"]
)

for chunk_id, document, metadata in zip(
    results["ids"],
    results["documents"],
    results["metadatas"]
):
    print("\nChunk ID:", chunk_id)
    print("Section:", metadata["section"])
    print("Content:", document)
    print("-" * 60)