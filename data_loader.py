import re
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


DATA_PATH = Path("library_data.xlsx")
EMBEDDINGS_PATH = Path("book_embeddings.npy")
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

TEXT_COLUMNS = ["Title", "Abstract", "Subject Headings", "Faculty"]
OPTIONAL_COLUMNS = ["Author", "Publisher", "Year", "ISBN", "Document Type"]


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_books(data_path: Path = DATA_PATH) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}. Please place library_data.xlsx in the project folder."
        )

    df = pd.read_excel(data_path)
    df.columns = df.columns.str.strip()

    missing = [col for col in TEXT_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing}")

    for col in TEXT_COLUMNS + OPTIONAL_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    df = df.fillna("")
    df["combined_text"] = df[TEXT_COLUMNS].astype(str).agg(" ".join, axis=1)
    df["cleaned_combined_text"] = df["combined_text"].apply(clean_text)

    return df


def load_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def load_or_create_embeddings(df: pd.DataFrame, model: SentenceTransformer) -> np.ndarray:
    if EMBEDDINGS_PATH.exists():
        embeddings = np.load(EMBEDDINGS_PATH)
        if len(embeddings) == len(df):
            return embeddings

    embeddings = model.encode(
        df["cleaned_combined_text"].tolist(),
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    np.save(EMBEDDINGS_PATH, embeddings)
    return embeddings


def safe_records(df: pd.DataFrame, columns: List[str]) -> list:
    available_columns = [col for col in columns if col in df.columns]
    output = df[available_columns].copy()
    output = output.replace({np.nan: ""})
    return output.to_dict(orient="records")
