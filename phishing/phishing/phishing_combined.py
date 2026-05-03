import re
import math
import joblib
import numpy as np
import streamlit as st
from urllib.parse import urlparse
from collections import Counter
from math import log2
import json

# -------------------------------------
# Load model
# -------------------------------------
try:
    model = joblib.load("model.pkl")
    ML_AVAILABLE = True
except:
    model = None
    ML_AVAILABLE = False

# Load feature names in correct order
with open("model_features.json", "r") as f:
    FEATURE_NAMES = json.load(f)


# -------------------------------------
# URL FEATURE EXTRACTOR (48 features)
# -------------------------------------
SENSITIVE_WORDS = [
 "secure","account","verify","update","login","bank","confirm","signin","webscr"
]

BRAND_NAMES = [
 "paypal","google","amazon","apple","outlook","microsoft","facebook"
]

def entropy(s):
    if not s: return 0
    p = Counter(s)
    total = len(s)
    return -sum((c/total) * log2(c/total) for c in p.values())

def extract_features_48(url):
    parsed = urlparse(url)
    host = parsed.netloc
    path = parsed.path
    query = parsed.query

    # basic string facts
    hostname = host.lower()
    full = url.lower()

    # helper counts
    def count(ch): return full.count(ch)

    # base features
    NumDots = host.count('.')
    SubdomainLevel = len(host.split('.')) - 2 if NumDots >= 1 else 0
    PathLevel = path.count('/')
    UrlLength = len(url)
    NumDash = full.count('-')
    NumDashInHostname = hostname.count('-')
    AtSymbol = count('@')
    TildeSymbol = count('~')
    NumUnderscore = count('_')
    NumPercent = count('%')
    NumQueryComponents = query.count('&') + 1 if query else 0
    NumAmpersand = count('&')
    NumHash = count('#')
    NumNumericChars = sum(c.isdigit() for c in url)
    NoHttps = 1 if not url.startswith("https") else 0
    RandomString = 1 if entropy(host) > 4.2 else 0
    IpAddress = 1 if re.match(r"^\d+\.\d+\.\d+\.\d+$", host) else 0
    DomainInSubdomains = any(b in host.split('.')[:-2] for b in BRAND_NAMES)
    DomainInPaths = any(b in path for b in BRAND_NAMES)
    HttpsInHostname = 1 if "https" in host else 0
    HostnameLength = len(host)
    PathLength = len(path)
    QueryLength = len(query)
    DoubleSlashInPath = 1 if '//' in path else 0

    # content semantic flags
    NumSensitiveWords = sum(w in full for w in SENSITIVE_WORDS)
    EmbeddedBrandName = sum(b in full for b in BRAND_NAMES)

    # the rest are HTML/JS/network context features — set to 0 safely
    PctExtHyperlinks = 0
    PctExtResourceUrls = 0
    ExtFavicon = 0
    InsecureForms = 0
    RelativeFormAction = 0
    ExtFormAction = 0
    AbnormalFormAction = 0
    PctNullSelfRedirectHyperlinks = 0
    FrequentDomainNameMismatch = 0
    FakeLinkInStatusBar = 0
    RightClickDisabled = 0
    PopUpWindow = 0
    SubmitInfoToEmail = 0
    IframeOrFrame = 0
    MissingTitle = 0
    ImagesOnlyInForm = 0

    # "RT" (response time / redirect tracking) not available live
    SubdomainLevelRT = SubdomainLevel
    UrlLengthRT = UrlLength
    PctExtResourceUrlsRT = 0
    AbnormalExtFormActionR = 0
    ExtMetaScriptLinkRT = 0
    PctExtNullSelfRedirectHyperlinksRT = 0

    # map in same order
    VALUES = [
        NumDots, SubdomainLevel, PathLevel, UrlLength, NumDash,
        NumDashInHostname, AtSymbol, TildeSymbol, NumUnderscore, NumPercent,
        NumQueryComponents, NumAmpersand, NumHash, NumNumericChars, NoHttps,
        RandomString, IpAddress, DomainInSubdomains, DomainInPaths,
        HttpsInHostname, HostnameLength, PathLength, QueryLength,
        DoubleSlashInPath, NumSensitiveWords, EmbeddedBrandName,
        PctExtHyperlinks, PctExtResourceUrls, ExtFavicon, InsecureForms,
        RelativeFormAction, ExtFormAction, AbnormalFormAction,
        PctNullSelfRedirectHyperlinks, FrequentDomainNameMismatch,
        FakeLinkInStatusBar, RightClickDisabled, PopUpWindow,
        SubmitInfoToEmail, IframeOrFrame, MissingTitle, ImagesOnlyInForm,
        SubdomainLevelRT, UrlLengthRT, PctExtResourceUrlsRT,
        AbnormalExtFormActionR, ExtMetaScriptLinkRT,
        PctExtNullSelfRedirectHyperlinksRT
    ]

    return np.array([VALUES], dtype=float)


# -------------------------------------
# HEURISTIC check (simple)
# -------------------------------------
def heuristic(url):
    s = 0
    f = []

    if len(url) > 80:
        f.append("long URL")
        s += 10

    if "@" in url:
        f.append("@ present")
        s += 15

    if url.startswith("http://"):
        f.append("not HTTPS")
        s += 15

    if re.match(r"^\d{1,3}(\.\d{1,3}){3}", url):
        f.append("raw IP")
        s += 25

    return min(s,100), f


# -------------------------------------
# STREAMLIT UI
# -------------------------------------
st.set_page_config(page_title="Phishing Detector", layout="centered")

import base64


def set_bg_from_local(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()

    st.markdown(
        f"""
        <style>
        [data-testid="stAppViewContainer"] {{
            background: url(data:image/png;base64,{encoded}) no-repeat center center fixed;
            background-size: cover;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )


set_bg_from_local("Bg.png")

st.markdown("""
<h1 style="
text-align:center;
background: linear-gradient(90deg, #2A0035 , #4C1D95 , #8B5CF6);
-webkit-background-clip: text;
color: transparent;
font-weight: 900;
">
PHISHING DETECTOR
</h1>
""", unsafe_allow_html=True)



url = st.text_input("Enter URL to check")

if st.button("Analyze"):

    if not url.strip():
        st.warning("Enter a URL first!")
    else:
        # ML
        if ML_AVAILABLE:
            feats = extract_features_48(url.strip())
            pred = model.predict(feats)[0]

            if pred == 1:
                st.error("🔴 ML Model says: PHISHING")
            else:
                st.success("🟢 ML Model says: LEGITIMATE")
        else:
            st.warning("⚠ ML Model missing. Showing heuristic only.")

        # Heuristic
        score, flags = heuristic(url)
        st.subheader("Heuristic score:")
        st.metric("Suspicion", score)

        if score >= 60:
            st.error("Highly Suspicious URL")
        elif score >= 30:
            st.warning("Possibly malicious")
        else:
            st.success("Likely safe")

        if flags:
            st.write("Flags:")
            for f in flags:
                st.write("- " + f)


# streamlit run phishing_combined.py