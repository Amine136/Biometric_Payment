"""
==================================================
Payment Knowledge Agent
==================================================

Role:
    Answer payment and banking questions using:

    - Local RAG (FAISS)
    - Tavily Web Search
    - Gemini

Public function:

    payment_knowledge_agent(question)

==================================================
"""

import os
import time

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from tavily import TavilyClient

from google import genai


# ==================================================
# Configuration
# ==================================================

DATA_PATH = "/content/drive/MyDrive/projet-3-2026-2027-telnet-agentic/Payment_Knowledge/documents"

FAISS_PATH = "/content/drive/MyDrive/projet-3-2026-2027-telnet-agentic/faiss_db"

GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"

TAVILY_API_KEY = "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"


# ==================================================
# Embedding model
# ==================================================

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ==================================================
# Load / Create FAISS
# ==================================================

if os.path.exists(FAISS_PATH):

    vector_db = FAISS.load_local(
        FAISS_PATH,
        embedding_model,
        allow_dangerous_deserialization=True
    )

else:

    documents = []

    for root, dirs, files in os.walk(DATA_PATH):

        for file in files:

            if file.endswith(".txt"):

                loader = TextLoader(
                    os.path.join(root, file),
                    encoding="utf-8"
                )

                documents.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(documents)

    vector_db = FAISS.from_documents(
        chunks,
        embedding_model
    )

    vector_db.save_local(
        FAISS_PATH
    )


# ==================================================
# External Tools
# ==================================================

tavily = TavilyClient(
    api_key=TAVILY_API_KEY
)

client = genai.Client(
    api_key=GEMINI_API_KEY
)


# ==================================================
# Local Retrieval
# ==================================================

def retrieve_local(question, k=4):

    return vector_db.similarity_search(
        question,
        k=k
    )


# ==================================================
# Web Search
# ==================================================

def web_search(question):

    response = tavily.search(
        query=question,
        max_results=3
    )

    texts = []

    for result in response["results"]:

        texts.append(
            result["content"]
        )

    return texts


# ==================================================
# Context Builder
# ==================================================

def build_context(question):

    local_docs = retrieve_local(question)

    local_context = "\n".join(
        [
            doc.page_content
            for doc in local_docs
        ]
    )

    web_context = "\n".join(
        web_search(question)
    )

    return f"""

LOCAL KNOWLEDGE

{local_context}


LATEST WEB INFORMATION

{web_context}

"""


# ==================================================
# LLM
# ==================================================

def ask_llm(question, context):

    prompt = f"""

You are a payment expert.

Use the provided context to answer professionally.

Context:

{context}


Question:

{question}

"""

    for _ in range(3):

        try:

            response = client.models.generate_content(

                model="gemini-2.5-flash-lite",

                contents=prompt

            )

            return response.text

        except Exception:

            time.sleep(5)

    return "LLM temporarily unavailable."


# ==================================================
# Public Agent Function
# ==================================================

def payment_knowledge_agent(question):

    context = build_context(question)

    answer = ask_llm(
        question,
        context
    )

    return answer