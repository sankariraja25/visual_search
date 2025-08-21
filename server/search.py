import faiss
import numpy as np
import pandas as pd
import torch
import open_clip
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
EMBEDDINGS_DIR = BASE_DIR / "/Users/sankariraja/Desktop/Project/visual_search/embeddings"
METADATA_PATH = BASE_DIR / "/Users/sankariraja/Desktop/Project/visual_search/metadata" / "images.parquet"
FAISS_INDEX_PATH = EMBEDDINGS_DIR / "faiss.index"
SHAPE_PATH = EMBEDDINGS_DIR / "shape.json"


metadata = pd.read_parquet(METADATA_PATH)
print(metadata.head())

index = faiss.read_index(str(FAISS_INDEX_PATH))
print("index dimension:", index.d, "size:", index.ntotal)


device = 'cuda' if torch.cuda.is_available() else 'cpu'
model, _, preprocess = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai", device=device)
tokenizer = open_clip.get_tokenizer("ViT-L-14")
model = model.to(device)
model.eval()

def encode_text(query: str) -> np.ndarray:
    with torch.no_grad():
        text = tokenizer([query]).to(device)
        text_features = model.encode_text(text)
        text_features /= text_features.norm(dim=-1, keepdim=True)
    return text_features.cpu().numpy().astype("float32")

def search(query: str, top_k: int =5):
    query_vec = encode_text(query)
    query_vec = query_vec.astype("float32")

    D, I = index.search(query_vec, top_k)

    results = []
    for idx, score in zip(I[0], D[0]):
        row = metadata.iloc[idx].to_dict()
        row["score"] = float(score)
        results.append(row)
    return results


if __name__ == "__main__":
    q = "sunset beach with palm trees"
    hits = search(q, top_k=3)
    print("query:", q)
    for h in hits:
        print(f" -> {h['local_path']} | score={h['score']:.4f} | caption={h.get('caption','')}")
