# ==========================================================
# Merchant Risk Agent
# ==========================================================

import os 
import joblib
import requests
import pandas as pd

import google.generativeai as genai

from tavily import TavilyClient

from urllib.parse import urlparse

import whois
import dns.resolver

from datetime import datetime



# ==========================================================
# API KEYS
# ==========================================================


GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"

TAVILY_API_KEY = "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"

VIRUSTOTAL_API_KEY = "46a8c77f5ebc50f5c0a7c73d4b840fe8dbb4679c267b8ab43391873d030d4fb7"



# ==========================================================
# Gemini
# ==========================================================


genai.configure(
    api_key=GEMINI_API_KEY
)


llm = genai.GenerativeModel(
    "gemini-2.5-flash"
)



# ==========================================================
# Tavily
# ==========================================================


tavily = TavilyClient(
    api_key=TAVILY_API_KEY
)



# ==========================================================
# Load ML Model
# ==========================================================


# Get project root directory
BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "merchant_risk_model.pkl"
)


merchant_model = joblib.load(
    MODEL_PATH
)


print("Merchant Risk Model loaded ✔")

# ==========================================================
# System Prompt
# ==========================================================


SYSTEM_PROMPT = """

You are a professional Merchant Risk Agent.


Your task is to evaluate whether a merchant website
is safe before payment.


Analyze:

- phishing probability
- domain reputation
- HTTPS security
- domain age
- blacklist reports
- external security information


Return:

1. Merchant Risk Score (0-100)

2. Risk Level:
LOW
MEDIUM
HIGH


3. Explanation

4. Recommendation


Never approve suspicious websites.

"""



# ==========================================================
# DNS Check
# ==========================================================


def dns_check(domain):

    try:

        dns.resolver.resolve(
            domain,
            "A"
        )

        return 1


    except:

        return -1



# ==========================================================
# Domain Age
# ==========================================================


def domain_age(domain):

    try:

        info = whois.whois(
            domain
        )


        creation = info.creation_date


        if isinstance(
            creation,
            list
        ):

            creation = creation[0]


        age = (
            datetime.now()
            -
            creation
        ).days


        if age > 365:

            return 1

        else:

            return -1


    except:

        return -1



# ==========================================================
# HTTPS Check
# ==========================================================


def https_check(url):

    try:

        requests.get(
            url,
            timeout=5
        )

        return 1


    except:

        return -1



# ==========================================================
# VirusTotal
# ==========================================================


def virustotal_check(url):


    endpoint = (
        "https://www.virustotal.com/api/v3/urls"
    )


    headers = {

        "x-apikey":
        VIRUSTOTAL_API_KEY

    }



    response = requests.post(

        endpoint,

        headers=headers,

        data={
            "url":url
        }

    )


    if response.status_code != 200:

        return {
            "malicious":0
        }



    scan_id = response.json()["data"]["id"]



    report = requests.get(

        f"https://www.virustotal.com/api/v3/analyses/{scan_id}",

        headers=headers

    )



    return (
        report
        .json()
        ["data"]
        ["attributes"]
        ["stats"]
    )



# ==========================================================
# Tavily Reputation
# ==========================================================


def tavily_reputation(url):


    results = tavily.search(


        query=f"""

Is this website safe?

{url}

phishing

scam

fraud

blacklist

""",

        max_results=5

    )


    context = ""


    for r in results["results"]:

        context += r["content"]



    return context



# ==========================================================
# Feature Extraction
# ==========================================================


def extract_url_features(url):


    features = {}


    parsed = urlparse(url)



    features["Index"] = 0


    features["UsingIP"] = 0


    features["LongURL"] = (
        1 if len(url)>75 else -1
    )


    features["ShortURL"] = -1


    features["Symbol@"] = (
        1 if "@" in url else -1
    )


    features["Redirecting//"] = (
        1 if "//" in url[7:] else -1
    )


    features["PrefixSuffix-"] = (
        -1 if "-" in parsed.netloc else 1
    )


    features["SubDomains"] = 1


    features["HTTPS"] = (
        1 if parsed.scheme=="https"
        else -1
    )


    features["DomainRegLen"] = 1

    features["Favicon"] = 1

    features["NonStdPort"] = 1

    features["HTTPSDomainURL"] = 1

    features["RequestURL"] = 1

    features["AnchorURL"] = 1



    features["LinksInScriptTags"] = 0

    features["ServerFormHandler"] = 0

    features["InfoEmail"] = 0

    features["AbnormalURL"] = 0

    features["WebsiteForwarding"] = 0

    features["StatusBarCust"] = 0

    features["DisableRightClick"] = 0

    features["UsingPopupWindow"] = 0

    features["IframeRedirection"] = 0

    features["AgeofDomain"] = 0

    features["DNSRecording"] = 0

    features["WebsiteTraffic"] = 0

    features["PageRank"] = 0

    features["GoogleIndex"] = 0

    features["LinksPointingToPage"] = 0

    features["StatsReport"] = 0



    return pd.DataFrame(
        [features]
    )



# ==========================================================
# Model Prediction
# ==========================================================


MODEL_COLUMNS = [

'Index',

'UsingIP',
'LongURL',
'ShortURL',
'Symbol@',
'Redirecting//',
'PrefixSuffix-',
'SubDomains',
'HTTPS',
'DomainRegLen',
'Favicon',
'NonStdPort',
'HTTPSDomainURL',
'RequestURL',
'AnchorURL',

'LinksInScriptTags',
'ServerFormHandler',
'InfoEmail',
'AbnormalURL',
'WebsiteForwarding',
'StatusBarCust',
'DisableRightClick',
'UsingPopupWindow',
'IframeRedirection',

'AgeofDomain',
'DNSRecording',
'WebsiteTraffic',
'PageRank',
'GoogleIndex',
'LinksPointingToPage',
'StatsReport'

]



def merchant_prediction(url):


    df = extract_url_features(
        url
    )


    df = df[MODEL_COLUMNS]



    prediction = merchant_model.predict(
        df
    )[0]



    probability = merchant_model.predict_proba(
        df
    )[0][1]



    return {


        "prediction":

        "Phishing"
        if prediction == 1
        else
        "Legitimate",


        "class":

        int(prediction),


        "phishing_probability":

        float(probability)

    }



# ==========================================================
# Main Agent
# ==========================================================


def merchant_risk_agent(url):


    ai_result = merchant_prediction(
        url
    )


    reputation = tavily_reputation(
        url
    )


    vt = virustotal_check(
        url
    )



    prompt = f"""

{SYSTEM_PROMPT}


Website:

{url}


AI Model result:

{ai_result}


VirusTotal:

{vt}


Web Reputation:

{reputation}


Generate final report.

"""



    response = llm.generate_content(
        prompt
    )



    return {


        "url":url,


        "prediction":ai_result,


        "report":response.text

    }