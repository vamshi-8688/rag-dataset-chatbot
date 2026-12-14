from pathlib import Path
import json
import pandas as pd


def load_dataset(file_path: str) -> pd.DataFrame:
    """Load a CSV or JSON dataset into a DataFrame."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix == ".json":
        try:
            df = pd.read_json(path)
        except ValueError:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            df = pd.DataFrame(data if isinstance(data, list) else data.get("data", []))
    else:
        raise ValueError("Supported dataset formats are .csv and .json")

    if df.empty:
        raise ValueError("The dataset is empty.")
    return df
