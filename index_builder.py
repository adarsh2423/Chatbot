import json
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np

PRODUCT_JSON_PATH = "products_sample.json"
INDEX_PATH = "faiss_index.bin"
EMBEDDINGS_PATH = "product_texts.json"

model = SentenceTransformer('all-MiniLM-L6-v2')

def load_products():
    with open(PRODUCT_JSON_PATH, 'r') as f:
        return json.load(f)

def product_to_text(product):
    return f"{product['name']} by {product['brand']}. Features: {', '.join(product['features'])}. Price: ₹{product['price']}. Specs: {product['specifications']}. Description: {product['description']}"

def build_index():
    products = load_products()
    texts = [product_to_text(p) for p in products]
    embeddings = model.encode(texts, show_progress_bar=True)

    index = faiss.IndexFlatL2(embeddings[0].shape[0])
    index.add(np.array(embeddings))

    # Save index
    faiss.write_index(index, INDEX_PATH)

    # Save mapped texts for retrieval
    with open(EMBEDDINGS_PATH, 'w') as f:
        json.dump(texts, f, indent=2)

    print("✅ FAISS index built and saved.")

if __name__ == "__main__":
    build_index()
