import faiss
import json
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from sentence_transformers import SentenceTransformer
import torch
import numpy as np

INDEX_PATH = "faiss_index.bin"
TEXTS_PATH = "product_texts.json"
TOP_K = 5

# Load everything
model = SentenceTransformer('all-MiniLM-L6-v2')
faiss_index = faiss.read_index(INDEX_PATH)

with open(TEXTS_PATH, 'r') as f:
    product_texts = json.load(f)

# GPT-2 setup
gpt_tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
gpt_model = GPT2LMHeadModel.from_pretrained("gpt2")
gpt_model.eval()

def search_products(query, top_k=TOP_K):
    query_vec = model.encode([query])
    D, I = faiss_index.search(np.array(query_vec), top_k)
    return [product_texts[i] for i in I[0]]

def generate_response(query, results):
    # Format product results as structured lines
    product_lines = ""
    for i, product in enumerate(results, 1):
        product_lines += (
            f"{i}. Product Name: {product.split(' by ')[0]}\n"
            f"   Brand & Category: {product.split(' by ')[1].split('.')[0]}\n"
            f"   {product.split('.')[1].strip()}\n\n"
        )

    # More structured and instructional prompt
    prompt = (
        "You are a helpful AI assistant for an e-commerce website. "
        "A user has asked the following question about products:\n\n"
        f"User: {query}\n\n"
        "Here are the top product matches:\n\n"
        f"{product_lines}"
        "Please suggest suitable products to the user from the list above, "
        "with a brief explanation for each suggestion. Respond in a friendly tone:\n\n"
        "Answer:"
    )

    input_ids = gpt_tokenizer.encode(prompt, return_tensors="pt")
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        output = gpt_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=input_ids.shape[1] + 150,
            pad_token_id=gpt_tokenizer.eos_token_id,
            do_sample=True,
            top_k=50,
            top_p=0.95,
            temperature=0.8
        )

    reply = gpt_tokenizer.decode(output[0], skip_special_tokens=True)
    return reply[len(prompt):].strip()


def get_bot_response(query):
    results = search_products(query)
    return generate_response(query, results)
