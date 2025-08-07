import faiss
import json
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from sentence_transformers import SentenceTransformer
import torch
import numpy as np

INDEX_PATH = "faiss_index.bin"
TEXTS_PATH = "product_texts.json"
TOP_K = 5

# Load models and data
embedder = SentenceTransformer('all-MiniLM-L6-v2')
faiss_index = faiss.read_index(INDEX_PATH)

with open(TEXTS_PATH, 'r', encoding='utf-8') as f:
    product_texts = json.load(f)

# GPT-2 setup
gpt_tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
gpt_model = GPT2LMHeadModel.from_pretrained("gpt2")
gpt_model.eval()

def search_products(query, top_k=TOP_K):
    query_vec = embedder.encode([query])
    D, I = faiss_index.search(np.array(query_vec), top_k)
    return [product_texts[i] for i in I[0]]

def generate_response(query, results, max_input_tokens=1000):
    prompt_intro = (
        "You are an intelligent shopping assistant on an e-commerce website. "
        "A user has asked the following question:\n\n"
        f"🧑 User: {query}\n\n"
        "📦 Here are some matching product descriptions:\n\n"
    )

    # Start building the prompt
    prompt = prompt_intro
    token_budget = max_input_tokens - len(gpt_tokenizer.encode(prompt_intro))

    selected_descriptions = []
    for desc in results:
        encoded = gpt_tokenizer.encode(desc)
        if len(encoded) < token_budget:
            selected_descriptions.append(desc)
            token_budget -= len(encoded)
        else:
            break  # stop when budget is exceeded

    # Rebuild the final prompt
    for i, desc in enumerate(selected_descriptions, 1):
        prompt += f"{i}. {desc.strip()}\n\n"

    prompt += (
        "✅ Based on the above descriptions, recommend the most relevant products to the user. "
        "Explain your recommendations clearly and only use the product information provided. "
        "Avoid making up features or models. Mention price and key highlights.\n\n"
        "🤖 Bot:"
    )

    input_ids = gpt_tokenizer.encode(prompt, return_tensors="pt")
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        output = gpt_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=min(input_ids.shape[1] + 150, 1024),  # prevent overflow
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
