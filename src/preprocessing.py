import pandas as pd


def prepare_documents(df: pd.DataFrame):
    """
    Convert each useful row into one searchable document.
    Returns (documents, metadata). Metadata preserves the original row.
    """
    clean = df.copy()
    clean = clean.dropna(how="all").drop_duplicates()

    documents = []
    metadata = []

    for row_number, (_, row) in enumerate(clean.iterrows(), start=1):
        fields = []
        original = {}
        for column, value in row.items():
            if pd.isna(value):
                continue
            value = str(value).strip()
            if not value:
                continue
            original[str(column)] = value
            fields.append(f"{column}: {value}")

        if fields:
            documents.append("\n".join(fields))
            metadata.append({
                "row_id": row_number,
                "source": f"Dataset row {row_number}",
                "record": original,
            })

    if not documents:
        raise ValueError("No usable text records found in the dataset.")
    return documents, metadata
