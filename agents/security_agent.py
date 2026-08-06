"""
==================================================
Security Agent
==================================================

Role:
    Detect suspicious payment transactions.

Tools:

    - XGBoost Fraud Model
    - Tavily Web Search
    - Gemini LLM

Public function:

    security_agent()

==================================================
"""


# ==================================================
# Imports
# ==================================================

import joblib
import pandas as pd
import numpy as np

from tavily import TavilyClient

from google import genai



# ==================================================
# Configuration
# ==================================================

GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"

TAVILY_API_KEY = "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"


MODEL_PATH = (
"/content/drive/MyDrive/projet-3-2026-2027-telnet-agentic/"
"Security Agent/security_model/security_model.pkl"
)


PREPROCESSOR_PATH = (
"/content/drive/MyDrive/projet-3-2026-2027-telnet-agentic/"
"Security Agent/security_model/preprocessor.pkl"
)



# ==================================================
# APIs initialization
# ==================================================

client = genai.Client(
    api_key=GEMINI_API_KEY
)


tavily = TavilyClient(
    api_key=TAVILY_API_KEY
)



# ==================================================
# Load ML model
# ==================================================

model = joblib.load(
    MODEL_PATH
)


preprocessor = joblib.load(
    PREPROCESSOR_PATH
)



# ==================================================
# Web Search
# ==================================================

def web_search(query):

    response = tavily.search(

        query=query,

        max_results=3

    )

    return response["results"]



# ==================================================
# Gemini LLM
# ==================================================

def ask_llm(prompt):

    response = client.models.generate_content(

        model="gemini-2.5-flash",

        contents=prompt

    )

    return response.text



# ==================================================
# Transaction preparation
# ==================================================

def prepare_transaction(

    step,

    transaction_type,

    amount,

    oldbalanceOrg,

    newbalanceOrig,

    oldbalanceDest,

    newbalanceDest

):


    data = {


        "step": float(step),


        "type": transaction_type,


        "amount": float(amount),


        "oldbalanceOrg": float(oldbalanceOrg),


        "newbalanceOrig": float(newbalanceOrig),


        "oldbalanceDest": float(oldbalanceDest),


        "newbalanceDest": float(newbalanceDest),


        "isFlaggedFraud": float(0)

    }


    return pd.DataFrame(
        [data]
    )



# ==================================================
# Fraud prediction
# ==================================================

def predict_transaction(transaction_df):


    transformed = preprocessor.transform(

        transaction_df

    )


    probability = model.predict_proba(

        transformed

    )[0][1]


    prediction = int(
        probability >= 0.5
    )


    return prediction, probability




# ==================================================
# Security Context
# ==================================================

def security_context():


    query = (

        "Latest online payment fraud trends "
        "banking cybersecurity"

    )


    results = web_search(query)


    context = ""


    for r in results:

        context += (
            r["content"]
            +
            "\n"
        )


    return context



# ==================================================
# Prompt Builder
# ==================================================

def build_prompt(

    transaction,

    prediction,

    probability,

    context

):


    return f"""


You are a cybersecurity expert specialized
in payment systems.


Fraud probability:

{probability:.2%}


Prediction:

{"Fraud" if prediction else "Legitimate"}



Latest security information:

{context}



Transaction:

{transaction}



Explain:

- why the transaction is safe or suspicious

- possible fraud indicators

- security recommendations


"""



# ==================================================
# Public Agent Function
# ==================================================

def security_agent(

    step,

    transaction_type,

    amount,

    oldbalanceOrg,

    newbalanceOrig,

    oldbalanceDest,

    newbalanceDest

):


    transaction = prepare_transaction(

        step,

        transaction_type,

        amount,

        oldbalanceOrg,

        newbalanceOrig,

        oldbalanceDest,

        newbalanceDest

    )


    prediction, probability = predict_transaction(

        transaction

    )


    context = security_context()



    prompt = build_prompt(

        transaction,

        prediction,

        probability,

        context

    )


    explanation = ask_llm(
        prompt
    )



    return {


        "prediction": prediction,


        "fraud_probability": float(probability),


        "llm_response": explanation

    }