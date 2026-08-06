# ==========================================================
# Comparison Agent
# ==========================================================

import json

import google.generativeai as genai

from tavily import TavilyClient



# ==========================================================
# API KEYS
# ==========================================================

GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"

TAVILY_API_KEY = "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"



# ==========================================================
# Gemini Configuration
# ==========================================================

genai.configure(
    api_key=GEMINI_API_KEY
)


llm = genai.GenerativeModel(
    "models/gemini-2.5-flash"
)



# ==========================================================
# Tavily Configuration
# ==========================================================

tavily = TavilyClient(
    api_key=TAVILY_API_KEY
)



# ==========================================================
# System Prompt
# ==========================================================

SYSTEM_PROMPT = """

You are a Payment Comparison Agent.

Your responsibilities are:

1. Detect automatically what payment technologies,
payment providers,
banking systems,
payment protocols,
or financial services
the user wants to compare.

2. Never assume only two items.

3. Compare any number of entities.

4. Use factual information.

5. Produce structured comparison tables.

6. Write a professional recommendation.

Return concise answers.

"""



# ==========================================================
# Entity Extraction
# ==========================================================

def extract_entities(question):

    prompt = f"""

Extract every payment-related entity.

Question:

{question}


Return ONLY JSON list.

Example:

["Visa","Mastercard","PayPal"]

"""


    response = llm.generate_content(
        prompt
    )


    text = response.text


    text = text.replace(
        "```json",
        ""
    )


    text = text.replace(
        "```",
        ""
    )


    return json.loads(text)



# ==========================================================
# Web Context Builder
# ==========================================================

def build_context(entities):

    context = ""


    for entity in entities:


        results = tavily.search(

            query=f"{entity} payment",

            search_depth="advanced",

            max_results=3

        )


        context += f"\n===== {entity} =====\n"


        for r in results["results"]:

            context += r["content"]

            context += "\n"



    return context



# ==========================================================
# Main Agent Function
# ==========================================================

def comparison_agent(question):


    # Step 1
    # Detect entities

    entities = extract_entities(
        question
    )



    # Step 2
    # Retrieve information

    context = build_context(
        entities
    )



    # Step 3
    # Generate comparison

    prompt = f"""

{SYSTEM_PROMPT}


User Question:

{question}


Context:

{context}



Generate:


1. A professional markdown comparison table.

2. Advantages.

3. Disadvantages.

4. Final recommendation.


Return markdown only.

"""


    response = llm.generate_content(
        prompt
    )



    return {

        "entities": entities,

        "answer": response.text

    }