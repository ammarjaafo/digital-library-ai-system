from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from data_loader import load_books, load_model, load_or_create_embeddings
from search_engine import LibrarySearchEngine
from recommender import LibraryRecommender


app = FastAPI(title="Digital Library AI System API")

df = load_books()
model = load_model()
embeddings = load_or_create_embeddings(df, model)

search_engine = LibrarySearchEngine(df, model, embeddings)
recommender = LibraryRecommender(df, embeddings, num_clusters=7)


class SearchRequest(BaseModel):
    query: str
    method: str = "semantic"
    faculty: Optional[str] = None
    document_type: Optional[str] = None
    author: Optional[str] = None
    publisher: Optional[str] = None
    isbn: Optional[str] = None
    from_year: Optional[int] = None
    to_year: Optional[int] = None
    sort_by: Optional[str] = None
    top_k: int = Field(default=10, ge=1, le=50)
    private: bool = False


class RecommendationRequest(BaseModel):
    title: str
    top_n: int = Field(default=5, ge=1, le=20)


@app.get("/")
def home():
    return {
        "message": "Digital Library AI System API is running",
        "endpoints": ["/search", "/autocomplete", "/recommend", "/clusters", "/failed-queries"],
    }


@app.post("/search")
def search_books(request: SearchRequest):
    try:
        return search_engine.search(
            query=request.query,
            method=request.method,
            faculty=request.faculty,
            document_type=request.document_type,
            author=request.author,
            publisher=request.publisher,
            isbn=request.isbn,
            from_year=request.from_year,
            to_year=request.to_year,
            sort_by=request.sort_by,
            top_k=request.top_k,
            private=request.private,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/autocomplete")
def autocomplete(prefix: str, limit: int = 10):
    return search_engine.autocomplete(prefix=prefix, limit=limit)


@app.post("/recommend")
def recommend_books(request: RecommendationRequest):
    result = recommender.recommend_by_title(title=request.title, top_n=request.top_n)

    if result.get("message") == "Title not found in dataset":
        raise HTTPException(status_code=404, detail=result["message"])

    return result


@app.get("/clusters")
def get_clusters():
    return recommender.cluster_summary()


@app.get("/failed-queries")
def get_failed_queries():
    return search_engine.get_failed_queries()
