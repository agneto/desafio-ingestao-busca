from search import search_prompt

import os
from dotenv import load_dotenv

from langchain_postgres import PGVector
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)

load_dotenv()

def main():
    chain = search_prompt()

    print("Chat iniciado (digite 'exit' para sair)\n")

    while True:
        question = input("Pergunta> ").strip()

        if question.lower() in ("exit", "quit"):
            break

        response = chain.invoke(question)
        print("\nResposta:")
        print(response.content)
        print("-" * 50)

if __name__ == "__main__":
    main()