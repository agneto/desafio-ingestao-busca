import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""

def search_prompt():
  for k in (
    "GOOGLE_API_KEY",
    "GOOGLE_EMBEDDING_MODEL",
    "PGVECTOR_URL",
    "PG_VECTOR_COLLECTION_NAME",
  ):
    if not os.getenv(k):
      raise RuntimeError(f"Environment variable {k} is not set")

    embeddings = GoogleGenerativeAIEmbeddings(
        model=os.getenv("GOOGLE_EMBEDDING_MODEL")
    )

    store = PGVector(
        embeddings=embeddings,
        collection_name=os.getenv("PG_VECTOR_COLLECTION_NAME"),
        connection=os.getenv("PGVECTOR_URL"),
        use_jsonb=True,
    )

    retriever = store.as_retriever(search_kwargs={"k": 4})

    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

    llm = ChatGoogleGenerativeAI(
        model=os.getenv("GOOGLE_CHAT_MODEL"),
        temperature=0,
    )

    chain = (
        {
            "contexto": retriever,
            "pergunta": RunnablePassthrough(),
        }
        | prompt
        | llm
    )

    return chain
