import pandas as pd

for file in ["labelled_v1.csv", "labelled.csv"]:
    df = pd.read_csv(file)

    print(f"\n{file}")
    print("Total questions:", len(df))
    print("Answerable:", df["answerable"].sum())
    print("Unanswerable:", (~df["answerable"]).sum())
    print("Relevant chunk IDs:")
    print(df["relevant_chunk_ids"].value_counts(dropna=False))