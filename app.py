from rule_based_bot import get_bot_response

def run_chat():
    print("💬 Product ChatBot Ready! Ask me anything about products.")
    print("Type 'exit' to quit.\n")
    while True:
        query = input("🧑 You: ")
        if query.lower() in ["exit", "quit"]:
            print("🤖 Bot: Goodbye!")
            break
        response = get_bot_response(query)
        print(f"🤖 Bot: {response}\n")

if __name__ == "__main__":
    run_chat()
