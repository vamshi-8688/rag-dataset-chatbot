import pandas as pd
from src.preprocessing import prepare_documents


def test_prepare_documents_drops_empty_and_duplicate_rows():
    df = pd.DataFrame([
        {"question": "What courses?", "answer": "B.Tech"},
        {"question": "What courses?", "answer": "B.Tech"},
        {"question": None, "answer": None},
    ])
    documents, metadata = prepare_documents(df)
    assert len(documents) == 1
    assert len(metadata) == 1
    assert "B.Tech" in documents[0]
