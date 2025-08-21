from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import uvicorn

from server.search import search

app = FastAPI(title="Visual Search API")

class SearchRequest(BaseModel):
    query: str
    top_k: int = 5

class SearchResult(BaseModel):
    image_path: str
    score: float

class SearchResponse(BaseModel):
    results: List[SearchResult]


@app.get("/ping")
def ping():
    return {"status": "ok"}


@app.post("/search", response_model=SearchResponse)
def search_endpoint(req: SearchRequest):
    results = search(req.query, top_k=req.top_k)
    return {"results": results}


if __name__ == "__main__":
    uvicorn.run("server.app:app", host="0.0.0.0", port=8000, reload=True)
