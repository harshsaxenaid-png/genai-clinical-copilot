import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from pathlib import Path

# =================================================
# Paths
# =================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

ARTICLES_FILE = DATA_DIR / "medical_articles.json"   # raw MedlinePlus data
INDEX_FILE = DATA_DIR / "medical_faiss.index"
META_FILE = DATA_DIR / "medical_metadata.json"

# =================================================
# Load medical articles
# =================================================
with open(ARTICLES_FILE, "r", encoding="utf-8") as f:
    articles = json.load(f)

texts = []
metadata = []

# =================================================
# Chunking strategy (IMPORTANT)
# - split by sentences
# - group 2–4 sentences per chunk
# - avoid tiny / noisy chunks
# =================================================
MIN_SENT_LEN = 40
MIN_CHUNK_LEN = 80
MAX_CHUNK_LEN = 300

for article in articles:
    disease = article.get("canonical_name") or article.get("disease_query", "Unknown")
    url = article.get("url", "")
    source = article.get("source", "medlineplus")
    content = article.get("content", "")

    # Sentence-level split (simple & robust)
    sentences = [
        s.strip() for s in content.split(".")
        if len(s.strip()) >= MIN_SENT_LEN
    ]

    chunk = ""
    for sent in sentences:
        if len(chunk) + len(sent) <= MAX_CHUNK_LEN:
            chunk += sent + ". "
        else:
            if len(chunk) >= MIN_CHUNK_LEN:
                texts.append(chunk.strip())
                metadata.append({
                    "disease": disease,
                    "source": source,
                    "url": url,
                    "text": chunk.strip()
                })
            chunk = sent + ". "

    # add last chunk
    if len(chunk) >= MIN_CHUNK_LEN:
        texts.append(chunk.strip())
        metadata.append({
            "disease": disease,
            "source": source,
            "url": url,
            "text": chunk.strip()
        })

print(f"✅ Total chunks created: {len(texts)}")

# =================================================
# Create embeddings
# =================================================
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True
).astype("float32")

# =================================================
# Build FAISS index
# =================================================
dim = embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(embeddings)

# =================================================
# Save index and metadata
# =================================================
faiss.write_index(index, str(INDEX_FILE))

with open(META_FILE, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)

print("🎉 FAISS index rebuilt successfully")
print("FAISS vectors:", index.ntotal)
print("Metadata entries:", len(metadata))
