import os
import json
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "/Users/sankariraja/Desktop/Project/visual_search/data")
META_DIR = os.path.join(os.path.dirname(__file__), "..", "/Users/sankariraja/Desktop/Project/visual_search/metadata")
EMB_DIR = os.path.join(os.path.dirname(__file__), "..", "/Users/sankariraja/Desktop/Project/visual_search/embeddings")

os.makedirs(META_DIR, exist_ok=True)

photos_csv = os.path.join(DATA_DIR, "photos_final.csv")
shape_json = os.path.join(EMB_DIR, "shape.json")
id_map_parquet = os.path.join(META_DIR, "id_map.parquet")
manifest_json = os.path.join(META_DIR, "manifest.json")


df = pd.read_csv(photos_csv)
df = df.sort_values("photo_id").reset_index(drop=True)

with open(shape_json, "r") as f:
    shape = json.load(f)

n, d = shape["n"], shape["d"]
assert len(df) >= n
df = df.iloc[:n]

id_map = df[["photo_id", "local_path", "photo_image_url"]].copy()
id_map.insert(0, "index_id", range(len(df)))

id_map.to_parquet(id_map_parquet, index=False)

manifest = {
    "id_map": os.path.relpath(id_map_parquet, start=os.path.dirname(__file__)),
    "shape": os.path.relpath(shape_json, start=os.path.dirname(__file__)),
}
with open(manifest_json, "w") as f:
    json.dump(manifest, f, indent=2)
