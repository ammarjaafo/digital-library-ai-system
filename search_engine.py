from typing import Dict, List, Optional

import pandas as pd
from rapidfuzz import process
from sentence_transformers import util

from data_loader import clean_text, safe_records


RESULT_COLUMNS = [
    "Title", "Author", "Publisher", "Year", "ISBN",
    "Document Type", "Subject Headings", "Abstract", "Faculty"
]


class LibrarySearchEngine:
    def __init__(self, df: pd.DataFrame, model, embeddings):
        self.df = df
        self.model = model
        self.embeddings = embeddings
        self.failed_queries = []

    def autocomplete(self, prefix: str, limit: int = 10) -> Dict:
        prefix = str(prefix).strip()
        if not prefix:
            return {"suggestions": []}

        titles = self.df["Title"].astype(str).tolist()
        startswith_matches = [title for title in titles if title.lower().startswith(prefix.lower())][:limit]

        if startswith_matches:
            return {"suggestions": startswith_matches}

        fuzzy_matches = process.extract(prefix, titles, limit=limit)
        suggestions = [match[0] for match in fuzzy_matches]

        if not suggestions:
            self.log_failed_query(prefix, "Autocomplete failed")

        return {"suggestions": suggestions}

    def apply_filters(
        self,
        faculty: Optional[str] = None,
        document_type: Optional[str] = None,
        author: Optional[str] = None,
        publisher: Optional[str] = None,
        isbn: Optional[str] = None,
        from_year: Optional[int] = None,
        to_year: Optional[int] = None,
        private: bool = False,
    ) -> pd.DataFrame:
        filtered_df = self.df.copy()

        if private and not faculty:
            raise ValueError("Faculty is required when private=True")

        if faculty:
            filtered_df = filtered_df[filtered_df["Faculty"].astype(str).str.lower() == faculty.lower()]

        if document_type:
            filtered_df = filtered_df[
                filtered_df["Document Type"].astype(str).str.lower() == document_type.lower()
            ]

        if author:
            filtered_df = filtered_df[
                filtered_df["Author"].astype(str).str.contains(author, case=False, na=False)
            ]

        if publisher:
            filtered_df = filtered_df[
                filtered_df["Publisher"].astype(str).str.contains(publisher, case=False, na=False)
            ]

        if isbn:
            filtered_df = filtered_df[
                filtered_df["ISBN"].astype(str).str.contains(isbn, case=False, na=False)
            ]

        if from_year is not None:
            years = pd.to_numeric(filtered_df["Year"], errors="coerce")
            filtered_df = filtered_df[years >= from_year]

        if to_year is not None:
            years = pd.to_numeric(filtered_df["Year"], errors="coerce")
            filtered_df = filtered_df[years <= to_year]

        return filtered_df

    def semantic_search(self, query: str, data: pd.DataFrame, top_k: int = 10) -> List[Dict]:
        cleaned_query = clean_text(query)
        query_embedding = self.model.encode(cleaned_query, convert_to_tensor=True)

        data_indices = data.index.tolist()
        data_embeddings = self.embeddings[data_indices]

        scores = util.cos_sim(query_embedding, data_embeddings)[0].cpu().numpy()
        top_indices = scores.argsort()[-top_k:][::-1]

        results_df = data.iloc[top_indices].copy()
        results_df["Similarity Score"] = [round(float(scores[i]), 4) for i in top_indices]

        return safe_records(results_df, RESULT_COLUMNS + ["Similarity Score"])

    def keyword_search(self, query: str, data: pd.DataFrame, top_k: int = 10) -> List[Dict]:
        keywords = clean_text(query).split()
        if not keywords:
            return []

        mask = data["cleaned_combined_text"].apply(
            lambda text: any(keyword in str(text) for keyword in keywords)
        )

        results_df = data[mask].head(top_k).copy()
        return safe_records(results_df, RESULT_COLUMNS)

    def search(
        self,
        query: str,
        method: str = "semantic",
        faculty: Optional[str] = None,
        document_type: Optional[str] = None,
        author: Optional[str] = None,
        publisher: Optional[str] = None,
        isbn: Optional[str] = None,
        from_year: Optional[int] = None,
        to_year: Optional[int] = None,
        sort_by: Optional[str] = None,
        top_k: int = 10,
        private: bool = False,
    ) -> Dict:
        filtered_df = self.apply_filters(
            faculty=faculty,
            document_type=document_type,
            author=author,
            publisher=publisher,
            isbn=isbn,
            from_year=from_year,
            to_year=to_year,
            private=private,
        )

        if filtered_df.empty:
            self.log_failed_query(query, "No records after filtering")
            return {"results": [], "total": 0, "message": "No results found after filtering"}

        if method == "semantic":
            results = self.semantic_search(query, filtered_df, top_k)
        elif method == "keyword":
            results = self.keyword_search(query, filtered_df, top_k)
        else:
            self.log_failed_query(query, "Invalid search method")
            return {"results": [], "total": 0, "message": "Invalid search method"}

        if sort_by == "year":
            results = sorted(results, key=lambda item: str(item.get("Year", "")))
        elif sort_by == "title":
            results = sorted(results, key=lambda item: str(item.get("Title", "")).lower())

        if not results:
            self.log_failed_query(query, "No matching results found")

        return {"results": results, "total": len(results)}

    def log_failed_query(self, query: str, reason: str) -> None:
        self.failed_queries.append({"query": query, "reason": reason})

    def get_failed_queries(self) -> Dict:
        return {"failed_queries": self.failed_queries}
