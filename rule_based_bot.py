import json
import re

# Load product data
with open('products_sample.json', 'r', encoding='utf-8') as f:
    products = json.load(f)

def parse_price_constraint(query):
    """Extract price constraint from user query."""
    match = re.search(r'under\s*₹?(\d+)', query)
    return int(match.group(1)) if match else None

def find_product_type(query):
    """Identify the product type (e.g., smartwatch, laptop)."""
    product_types = ['smartwatch', 'laptop', 'headphones', 'tablet']
    for pt in product_types:
        if pt in query.lower():
            return pt
    return None

def get_filtered_products(query):
    """Return matching products based on query and JSON dataset."""
    product_type = find_product_type(query)
    price_limit = parse_price_constraint(query)

    matches = []
    f=0
    for p in products:
        name = p.get("name", "").lower()
        price = p.get("price", 0)
        if name in query.lower():
            if price_limit is None or price <= price_limit:
                matches.append(p)
                f=1
                break
    if f==0:
        for p in products:
            name = p.get("name", "").lower()
            price = p.get("price", 0)
            if product_type and product_type in name:
                if price_limit is None or price <= price_limit:
                    matches.append(p)

    return matches

def generate_response(query):
    """Generate structured response from matched products."""
    matched_products = get_filtered_products(query)

    if not matched_products:
        return "Sorry, I couldn't find any products matching your query."

    response = "Here are the details:\n"
    for i, p in enumerate(matched_products[:10], 1):
        specs = p.get('specifications')
        specs_str = ', '.join(f"{k}: {v}" for k, v in specs.items()) if isinstance(specs, dict) else "Not available"
        response += (
            f"{i}. {p.get('name')}\n"
            f"   Features: {p.get('features')}\n"
            f"   Price: ₹{p.get('price')}\n"
            f"   Specs: {specs_str}\n\n"
        )

    return response.strip()

def get_bot_response(query):
    return generate_response(query)