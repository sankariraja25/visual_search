import faiss
import numpy as np
import json
import os

embeddings_dir = "/Users/sankariraja/Desktop/Project/visual_search/embeddings"
embeddings_path = os.path.join(embeddings_dir, "embeddings.f16.memmap")
shape_path = os.path.join(embeddings_dir, "shape.json")
index_path = os.path.join(embeddings_dir, "faiss.index")

with open(shape_path, "r") as f:
    shape = json.load(f)
num_embeddings, dim = shape["n"], shape["d"]

embeddings = np.memmap(embeddings_path, dtype="float16", mode="r", shape=(num_embeddings, dim))
embeddings = embeddings.astype("float32")


index = faiss.IndexFlatL2(dim)
index.add(embeddings)

faiss.write_index(index, index_path)
