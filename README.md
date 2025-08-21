# Visual Search Engine  

A simple **image search system** that allows you to query with text and retrieve the most relevant images.  

This project uses **CLIP embeddings**, **FAISS index**, and a **search pipeline**.  

##  Project Structure  

```

visual-search/
├─ data/
│  ├─ photos\_url.csv            # Original image URLs
│  └─ images/                   # Downloaded images (0001.jpg, 0002.jpg …)
├─ embeddings/
│  ├─ embeddings.f16.memmap     # Precomputed image embeddings
│  ├─ shape.json                # Embedding dimensions
│  └─ index.faiss               # FAISS index for fast retrieval
├─ metadata/
│  └─ images.parquet            # Metadata + captions + tags
├─ scripts/
│  ├─ download\_images.py        # Fetch images from CSV
│  ├─ preprocess\_embeddings.py  # Extract embeddings
│  ├─ build\_faiss\_index.py      # Build FAISS index
│  └─ build\_id\_map.py           # Map embeddings → images
├─ server/
│  ├─ search.py                 # Text-to-image search logic
│  └─ (other placeholder files for API/UI)
└─ README.md

````

---

## Setup  

1. **Clone repo**  
```bash
git clone https://github.com/your-username/visual-search.git
cd visual-search
````

2. **Create virtual environment**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

3. **Install dependencies**

```bash
pip install -r requirements.txt
```

---

##  Steps to Run (Completed till Search)

### 1. Download Images

Fetch all images from `data/photos_url.csv` and save into `data/images/`.

```bash
python scripts/download_images.py
```

### 2. Preprocess Embeddings

Generate CLIP embeddings for downloaded images.

```bash
python scripts/preprocess_embeddings.py
```

This creates:

* `embeddings/embeddings.f16.memmap`
* `embeddings/shape.json`

### 3. Build FAISS Index

```bash
python scripts/build_faiss_index.py
```

This creates:

* `embeddings/index.faiss`

### 4. Build ID Map

Links FAISS embeddings to local image files.

```bash
python scripts/build_id_map.py
```

### 5. Search Images (Current Stage)

Run text-to-image search directly:

```bash
python server/search.py
```

Example query (inside script):

```python
results = search("a red car on the street")
print(results)
```

Example output:

```
[("data/images/0005.jpg", 0.72), ("data/images/0132.jpg", 0.68), ...]
```

---

## Current Status

* Image download ✅
* Embeddings generation ✅
* FAISS index ✅
* ID mapping ✅
* Basic text search ✅

Next planned steps (not yet implemented):

* FastAPI server (`server/app.py`)
* Web frontend (`web/`)
* Explainability (heatmaps)

---