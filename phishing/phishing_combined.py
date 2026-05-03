import re
import math
import joblib
import numpy as np
import streamlit as st
from urllib.parse import urlparse
from collections import Counter
from math import log2
import json
import base64

# ═══════════════════════════════════════════════════════════════
#  LOAD MODEL & FEATURES
# ═══════════════════════════════════════════════════════════════

try:
    model = joblib.load("model.pkl")
    ML_AVAILABLE = True
except Exception:
    model = None
    ML_AVAILABLE = False

with open("model_features.json", "r") as f:
    FEATURE_NAMES = json.load(f)


# ═══════════════════════════════════════════════════════════════
#  CONSTANTS
# ═══════════════════════════════════════════════════════════════

SENSITIVE_WORDS = [
    "secure", "account", "verify", "update", "login", "bank",
    "confirm", "signin", "webscr", "password", "credential",
    "payment", "billing", "wallet", "support", "helpdesk"
]

BRAND_NAMES = [
    "paypal", "google", "amazon", "apple", "outlook", "microsoft",
    "facebook", "instagram", "discord", "steam", "linkedin",
    "twitter", "github", "netflix", "dropbox", "whatsapp"
]

# TLDs commonly abused in phishing
SUSPICIOUS_TLDS = {
    "top", "xyz", "buzz", "cam", "live", "work", "cc", "cyou",
    "me", "shop", "site", "info", "tech", "page", "link",
    "store", "dev", "online", "click", "rest", "gq", "cf",
    "ga", "ml", "tk", "pw", "zip", "mov"
}

REPUTABLE_TLDS = {
    "com", "org", "net", "edu", "gov", "io", "co",
    "uk", "in", "de", "fr", "jp", "au", "ca"
}


# ═══════════════════════════════════════════════════════════════
#  HELPER: ENTROPY
# ═══════════════════════════════════════════════════════════════

def entropy(s):
    """Shannon entropy of a string — high entropy = random-looking."""
    if not s:
        return 0
    p = Counter(s)
    total = len(s)
    return -sum((c / total) * log2(c / total) for c in p.values())


# ═══════════════════════════════════════════════════════════════
#  MODULE 1 — ML FEATURE EXTRACTOR  (48 features, same order as
#              model_features.json so model.predict() works)
# ═══════════════════════════════════════════════════════════════

def extract_features_48(url: str) -> np.ndarray:
    """
    Returns a (1, 48) numpy array of URL features in the exact order
    the trained model expects (defined by model_features.json).
    """
    parsed   = urlparse(url)
    host     = parsed.netloc          # e.g.  evil.google.com-login.top
    path     = parsed.path            # e.g.  /auth/login.php
    query    = parsed.query           # e.g.  user=foo&token=bar
    hostname = host.lower()
    full     = url.lower()

    def count(ch):
        return full.count(ch)

    # ── structural / lexical ──────────────────────────────────
    NumDots              = host.count(".")
    SubdomainLevel       = len(host.split(".")) - 2 if NumDots >= 1 else 0
    PathLevel            = path.count("/")
    UrlLength            = len(url)
    NumDash              = full.count("-")
    NumDashInHostname    = hostname.count("-")
    AtSymbol             = count("@")
    TildeSymbol          = count("~")
    NumUnderscore        = count("_")
    NumPercent           = count("%")
    NumQueryComponents   = query.count("&") + 1 if query else 0
    NumAmpersand         = count("&")
    NumHash              = count("#")
    NumNumericChars      = sum(c.isdigit() for c in url)
    NoHttps              = 0 if url.startswith("https") else 1
    RandomString         = 1 if entropy(host) > 4.2 else 0
    IpAddress            = 1 if re.match(r"^\d+\.\d+\.\d+\.\d+$", host) else 0
    DomainInSubdomains   = int(any(b in host.split(".")[:-2] for b in BRAND_NAMES))
    DomainInPaths        = int(any(b in path for b in BRAND_NAMES))
    HttpsInHostname      = 1 if "https" in host else 0
    HostnameLength       = len(host)
    PathLength           = len(path)
    QueryLength          = len(query)
    DoubleSlashInPath    = 1 if "//" in path else 0
    NumSensitiveWords    = sum(w in full for w in SENSITIVE_WORDS)
    EmbeddedBrandName    = sum(b in full for b in BRAND_NAMES)

    # ── HTML/JS features — unavailable from URL alone → 0 ────
    PctExtHyperlinks                  = 0
    PctExtResourceUrls                = 0
    ExtFavicon                        = 0
    InsecureForms                     = 0
    RelativeFormAction                = 0
    ExtFormAction                     = 0
    AbnormalFormAction                = 0
    PctNullSelfRedirectHyperlinks     = 0
    FrequentDomainNameMismatch        = 0
    FakeLinkInStatusBar               = 0
    RightClickDisabled                = 0
    PopUpWindow                       = 0
    SubmitInfoToEmail                 = 0
    IframeOrFrame                     = 0
    MissingTitle                      = 0
    ImagesOnlyInForm                  = 0

    # ── RT / redirect-tracking features ──────────────────────
    SubdomainLevelRT                  = SubdomainLevel
    UrlLengthRT                       = UrlLength
    PctExtResourceUrlsRT              = 0
    AbnormalExtFormActionR            = 0
    ExtMetaScriptLinkRT               = 0
    PctExtNullSelfRedirectHyperlinksRT = 0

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


# ═══════════════════════════════════════════════════════════════
#  MODULE 2 — HEURISTIC SCORE  (0–100, higher = more suspicious)
# ═══════════════════════════════════════════════════════════════

def heuristic_score(url: str) -> tuple[int, list[str]]:
    """
    Quick rule-based suspicion score.
    Returns (score 0-100, list of human-readable flag strings).
    """
    score  = 0
    flags  = []
    parsed = urlparse(url)
    host   = parsed.netloc.lower()
    full   = url.lower()

    # Protocol
    if url.startswith("http://"):
        score += 15
        flags.append("Not HTTPS — unencrypted connection")

    # Raw IP instead of domain
    if re.match(r"^\d{1,3}(\.\d{1,3}){3}", host):
        score += 25
        flags.append("Raw IP address used instead of domain")

    # URL length
    if len(url) > 100:
        score += 15
        flags.append(f"Very long URL ({len(url)} chars)")
    elif len(url) > 75:
        score += 8
        flags.append(f"Long URL ({len(url)} chars)")

    # @ symbol tricks the browser into ignoring the host part before @
    if "@" in url:
        score += 20
        flags.append("@ symbol present — classic redirect trick")

    # Brand name embedded in subdomain (e.g. google.com-evil.top)
    parts = host.split(".")
    subdomain_part = ".".join(parts[:-2]) if len(parts) > 2 else ""
    if any(b in subdomain_part for b in BRAND_NAMES):
        score += 20
        flags.append("Legitimate brand name spoofed in subdomain")

    # 'https' literally written inside the hostname
    if "https" in host:
        score += 15
        flags.append('"https" keyword found inside hostname — visual trick')

    # Suspicious TLD
    tld = parts[-1] if parts else ""
    if tld in SUSPICIOUS_TLDS:
        score += 12
        flags.append(f"Suspicious TLD (.{tld})")

    # Excessive dashes in hostname
    dashes = host.count("-")
    if dashes >= 4:
        score += 10
        flags.append(f"Many dashes in hostname ({dashes})")
    elif dashes >= 2:
        score += 5
        flags.append(f"Dashes in hostname ({dashes})")

    # Deep subdomain levels
    subdomain_depth = len(parts) - 2
    if subdomain_depth >= 3:
        score += 10
        flags.append(f"Deep subdomain nesting (level {subdomain_depth})")

    # Sensitive keywords
    found_sensitive = [w for w in SENSITIVE_WORDS if w in full]
    if len(found_sensitive) >= 3:
        score += 12
        flags.append(f"Multiple sensitive words: {', '.join(found_sensitive[:4])}")
    elif len(found_sensitive) >= 1:
        score += 5
        flags.append(f"Sensitive word(s): {', '.join(found_sensitive)}")

    # Tilde (often used in old CGI phishing paths)
    if "~" in url:
        score += 8
        flags.append("Tilde (~) in URL")

    # Double slash in path
    if "//" in parsed.path:
        score += 8
        flags.append("Double slash (//) inside path")

    # Encoded characters (obfuscation)
    pct_count = full.count("%")
    if pct_count > 5:
        score += 8
        flags.append(f"Heavy URL encoding ({pct_count} % chars)")

    # High-entropy hostname (random-looking = DGA or obfuscated)
    host_entropy = entropy(host)
    if host_entropy > 4.5:
        score += 12
        flags.append(f"Hostname looks randomly generated (entropy {host_entropy:.1f})")

    return min(score, 100), flags


# ═══════════════════════════════════════════════════════════════
#  MODULE 3 — SSL / CERTIFICATE TRUST SCORE  (0–100)
#
#  NOTE: This is a *structural* SSL analysis based on URL anatomy.
#        True certificate verification (OCSP, chain, expiry) requires
#        an active TLS handshake with the server — not possible here
#        without network access.  What we CAN analyse from the URL:
#          • Protocol (http vs https)              → 30 pts
#          • TLD reputation                        → 20 pts
#          • Hostname length (certs on long hosts) → 10 pts
#          • Dashes in hostname                    → 10 pts
#          • Brand spoofing in subdomain           → 15 pts
#          • "https" keyword inside hostname       → 10 pts
#          • IP address usage                      → 5 pts
#
#  Higher score = more trustworthy.
# ═══════════════════════════════════════════════════════════════

def ssl_score(url: str) -> tuple[int, list[dict]]:
    """
    Returns (score 0-100, list of check dicts).
    Each check dict: { 'label': str, 'passed': bool, 'points': int, 'detail': str }
    """
    parsed = urlparse(url)
    host   = parsed.netloc.lower()
    parts  = host.split(".")
    tld    = parts[-1] if parts else ""
    subdomain_part = ".".join(parts[:-2]) if len(parts) > 2 else ""

    checks = []

    # ── Check 1: HTTPS protocol (30 pts) ─────────────────────
    passed = url.startswith("https://")
    checks.append({
        "label":   "HTTPS protocol in use",
        "passed":  passed,
        "points":  30,
        "earned":  30 if passed else 0,
        "detail":  "Connection is encrypted via TLS" if passed
                   else "Site uses plain HTTP — no encryption"
    })

    # ── Check 2: Reputable TLD (20 pts) ──────────────────────
    tld_ok = tld in REPUTABLE_TLDS
    tld_bad = tld in SUSPICIOUS_TLDS
    checks.append({
        "label":   "Reputable top-level domain",
        "passed":  tld_ok,
        "points":  20,
        "earned":  20 if tld_ok else 0,
        "detail":  f".{tld} is a trusted TLD" if tld_ok
                   else (f".{tld} is commonly abused in phishing" if tld_bad
                         else f".{tld} is an uncommon TLD")
    })

    # ── Check 3: No brand spoofed in subdomain (15 pts) ──────
    brand_sub = [b for b in BRAND_NAMES if b in subdomain_part]
    passed = len(brand_sub) == 0
    checks.append({
        "label":   "No brand spoofing in subdomain",
        "passed":  passed,
        "points":  15,
        "earned":  15 if passed else 0,
        "detail":  "Subdomain does not impersonate a known brand" if passed
                   else f"Spoofs brand: {', '.join(brand_sub)}"
    })

    # ── Check 4: 'https' not written inside hostname (10 pts) ─
    passed = "https" not in host
    checks.append({
        "label":   '"https" not embedded in hostname',
        "passed":  passed,
        "points":  10,
        "earned":  10 if passed else 0,
        "detail":  "Hostname does not contain the string 'https'" if passed
                   else "Contains 'https' in hostname to visually deceive users"
    })

    # ── Check 5: Hostname length < 30 chars (10 pts) ─────────
    passed = len(host) < 30
    checks.append({
        "label":   "Hostname length reasonable (< 30)",
        "passed":  passed,
        "points":  10,
        "earned":  10 if passed else 0,
        "detail":  f"Hostname is {len(host)} chars — within normal range" if passed
                   else f"Hostname is {len(host)} chars — unusually long"
    })

    # ── Check 6: Minimal dashes in hostname (10 pts) ─────────
    dashes = host.count("-")
    passed = dashes <= 1
    checks.append({
        "label":   "Minimal dashes in hostname (≤ 1)",
        "passed":  passed,
        "points":  10,
        "earned":  10 if passed else 0,
        "detail":  f"Only {dashes} dash(es) — normal" if passed
                   else f"{dashes} dashes — typical of impersonation domains"
    })

    # ── Check 7: Domain, not raw IP (5 pts) ──────────────────
    passed = not bool(re.match(r"^\d+\.\d+\.\d+\.\d+$", host))
    checks.append({
        "label":   "Uses domain name, not raw IP",
        "passed":  passed,
        "points":  5,
        "earned":  5 if passed else 0,
        "detail":  "Proper domain name — SSL certificates require domains" if passed
                   else "Raw IP used — CAs don't issue DV certs to plain IPs"
    })

    total = sum(c["earned"] for c in checks)
    return total, checks


# ═══════════════════════════════════════════════════════════════
#  CSS HELPER
# ═══════════════════════════════════════════════════════════════

def set_bg_from_local(image_file: str):
    try:
        with open(image_file, "rb") as f:
            encoded = base64.b64encode(f.read()).decode()
        st.markdown(
            f"""
            <style>
            [data-testid="stAppViewContainer"] {{
                background: url(data:image/png;base64,{encoded}) no-repeat center center fixed;
                background-size: cover;
            }}
            [data-testid="stHeader"] {{ background: transparent; }}
            </style>
            """,
            unsafe_allow_html=True
        )
    except FileNotFoundError:
        pass   # bg image optional


def inject_custom_css():
    st.markdown("""
    <style>
    /* ── Google Font ───────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;700;800&display=swap');

    /* ── Root palette ──────────────────────────────────────── */
    :root {
        --bg-glass:    rgba(10, 4, 20, 0.72);
        --bg-card:     rgba(255, 255, 255, 0.04);
        --bg-card-h:   rgba(255, 255, 255, 0.07);
        --border:      rgba(255, 255, 255, 0.08);
        --border-h:    rgba(255, 255, 255, 0.18);
        --purple:      #8B5CF6;
        --purple-dark: #4C1D95;
        --purple-glow: rgba(139, 92, 246, 0.35);
        --red:         #F87171;
        --red-bg:      rgba(248, 113, 113, 0.12);
        --amber:       #FBBF24;
        --amber-bg:    rgba(251, 191, 36, 0.12);
        --green:       #34D399;
        --green-bg:    rgba(52, 211, 153, 0.12);
        --text:        rgba(255,255,255,0.92);
        --text-muted:  rgba(255,255,255,0.45);
        --mono:        'Space Mono', monospace;
        --display:     'Syne', sans-serif;
    }

    /* ── Global resets ─────────────────────────────────────── */
    html, body, .stApp { font-family: var(--display); color: var(--text); }

    /* ── Scrollbar ─────────────────────────────────────────── */
    ::-webkit-scrollbar { width: 4px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: var(--purple); border-radius: 2px; }

    /* ── Main container glass ──────────────────────────────── */
    .main .block-container {
        max-width: 760px;
        margin: 0 auto;
        padding: 2rem 1.5rem 4rem;
        background: var(--bg-glass);
        backdrop-filter: blur(24px);
        -webkit-backdrop-filter: blur(24px);
        border-radius: 20px;
        border: 1px solid var(--border);
        box-shadow: 0 0 60px rgba(139,92,246,0.12), 0 24px 64px rgba(0,0,0,0.5);
        margin-top: 2rem;
    }

    /* ── Hero title ────────────────────────────────────────── */
    .hero-title {
        font-family: var(--display);
        font-size: clamp(2rem, 5vw, 3rem);
        font-weight: 800;
        letter-spacing: -0.02em;
        text-align: center;
        background: linear-gradient(135deg, #C4B5FD 0%, #8B5CF6 40%, #6D28D9 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.25rem;
        line-height: 1.1;
    }
    .hero-sub {
        text-align: center;
        font-family: var(--mono);
        font-size: 0.72rem;
        color: var(--text-muted);
        letter-spacing: 0.2em;
        text-transform: uppercase;
        margin-bottom: 2.5rem;
    }

    /* ── URL input ─────────────────────────────────────────── */
    .stTextInput > div > div > input {
        background: rgba(255,255,255,0.05) !important;
        border: 1px solid var(--border-h) !important;
        border-radius: 12px !important;
        color: var(--text) !important;
        font-family: var(--mono) !important;
        font-size: 0.85rem !important;
        padding: 0.75rem 1rem !important;
        transition: border-color 0.2s, box-shadow 0.2s;
    }
    .stTextInput > div > div > input:focus {
        border-color: var(--purple) !important;
        box-shadow: 0 0 0 3px var(--purple-glow) !important;
    }
    .stTextInput label {
        color: var(--text-muted) !important;
        font-family: var(--mono) !important;
        font-size: 0.75rem !important;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }

    /* ── Analyze button ────────────────────────────────────── */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #6D28D9, #8B5CF6) !important;
        color: #fff !important;
        border: none !important;
        border-radius: 12px !important;
        font-family: var(--display) !important;
        font-weight: 700 !important;
        font-size: 0.95rem !important;
        letter-spacing: 0.08em;
        padding: 0.75rem 2rem !important;
        cursor: pointer;
        transition: opacity 0.2s, transform 0.1s;
    }
    .stButton > button:hover { opacity: 0.88; transform: translateY(-1px); }
    .stButton > button:active { transform: translateY(0); }

    /* ── Section card ──────────────────────────────────────── */
    .section-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
        transition: border-color 0.2s;
    }
    .section-card:hover { border-color: var(--border-h); }

    /* ── Section heading ───────────────────────────────────── */
    .section-heading {
        font-family: var(--mono);
        font-size: 0.68rem;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        color: var(--text-muted);
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid var(--border);
    }

    /* ── Verdict banner ────────────────────────────────────── */
    .verdict-phishing {
        background: var(--red-bg);
        border: 1px solid rgba(248,113,113,0.3);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
    }
    .verdict-safe {
        background: var(--green-bg);
        border: 1px solid rgba(52,211,153,0.3);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
    }
    .verdict-warn {
        background: var(--amber-bg);
        border: 1px solid rgba(251,191,36,0.3);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
    }
    .verdict-title {
        font-family: var(--display);
        font-size: 1.4rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }
    .verdict-desc {
        font-family: var(--mono);
        font-size: 0.75rem;
        opacity: 0.7;
    }

    /* ── Score metrics row ─────────────────────────────────── */
    .metrics-row {
        display: grid;
        grid-template-columns: 1fr 1fr 1fr;
        gap: 10px;
        margin-bottom: 1rem;
    }
    .metric-box {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1rem 1.1rem;
        text-align: center;
    }
    .metric-label {
        font-family: var(--mono);
        font-size: 0.62rem;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        color: var(--text-muted);
        margin-bottom: 0.4rem;
    }
    .metric-value {
        font-family: var(--mono);
        font-size: 2rem;
        font-weight: 700;
        line-height: 1;
    }
    .metric-unit {
        font-family: var(--mono);
        font-size: 0.7rem;
        color: var(--text-muted);
        margin-top: 0.3rem;
    }

    /* ── Progress bar ──────────────────────────────────────── */
    .bar-wrap {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 9px;
    }
    .bar-label {
        font-family: var(--mono);
        font-size: 0.72rem;
        color: var(--text-muted);
        width: 190px;
        flex-shrink: 0;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .bar-track {
        flex: 1;
        height: 5px;
        background: rgba(255,255,255,0.07);
        border-radius: 3px;
        overflow: hidden;
    }
    .bar-fill {
        height: 100%;
        border-radius: 3px;
        transition: width 0.5s cubic-bezier(0.4,0,0.2,1);
    }
    .bar-val {
        font-family: var(--mono);
        font-size: 0.7rem;
        color: var(--text-muted);
        width: 28px;
        text-align: right;
    }

    /* ── SSL check rows ────────────────────────────────────── */
    .ssl-check {
        display: flex;
        align-items: flex-start;
        gap: 10px;
        padding: 0.55rem 0;
        border-bottom: 1px solid var(--border);
        font-family: var(--mono);
        font-size: 0.78rem;
    }
    .ssl-check:last-child { border-bottom: none; }
    .ssl-icon {
        font-size: 0.85rem;
        flex-shrink: 0;
        margin-top: 1px;
    }
    .ssl-text { flex: 1; }
    .ssl-name { color: var(--text); margin-bottom: 1px; }
    .ssl-detail { color: var(--text-muted); font-size: 0.68rem; }
    .ssl-pts {
        font-size: 0.7rem;
        padding: 2px 8px;
        border-radius: 99px;
        flex-shrink: 0;
    }

    /* ── Flag chips ────────────────────────────────────────── */
    .flags-wrap {
        display: flex;
        flex-wrap: wrap;
        gap: 7px;
        margin-top: 0.5rem;
    }
    .flag-chip {
        font-family: var(--mono);
        font-size: 0.68rem;
        padding: 4px 12px;
        border-radius: 99px;
        background: var(--red-bg);
        border: 1px solid rgba(248,113,113,0.25);
        color: #FCA5A5;
        letter-spacing: 0.02em;
    }
    .flag-chip-ok {
        font-family: var(--mono);
        font-size: 0.68rem;
        padding: 4px 12px;
        border-radius: 99px;
        background: var(--green-bg);
        border: 1px solid rgba(52,211,153,0.25);
        color: #6EE7B7;
        letter-spacing: 0.02em;
    }

    /* ── ML result badge ───────────────────────────────────── */
    .ml-badge {
        display: inline-block;
        font-family: var(--mono);
        font-size: 0.78rem;
        padding: 6px 16px;
        border-radius: 99px;
        font-weight: 700;
        letter-spacing: 0.08em;
    }
    .ml-badge-phish { background: var(--red-bg); border: 1px solid rgba(248,113,113,0.3); color: #FCA5A5; }
    .ml-badge-legit { background: var(--green-bg); border: 1px solid rgba(52,211,153,0.3); color: #6EE7B7; }
    .ml-badge-na    { background: rgba(255,255,255,0.05); border: 1px solid var(--border); color: var(--text-muted); }

    /* ── URL display ───────────────────────────────────────── */
    .url-display {
        font-family: var(--mono);
        font-size: 0.72rem;
        color: var(--text-muted);
        word-break: break-all;
        padding: 0.6rem 0.9rem;
        background: rgba(255,255,255,0.03);
        border: 1px solid var(--border);
        border-radius: 8px;
        margin-bottom: 1rem;
    }

    /* ── Streamlit tweaks ──────────────────────────────────── */
    div[data-testid="stMetricValue"]  { font-family: var(--mono) !important; }
    .stAlert { border-radius: 12px !important; }
    footer { display: none; }
    #MainMenu { visibility: hidden; }
    </style>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
#  COLOUR HELPERS
# ═══════════════════════════════════════════════════════════════

def risk_color(score: int) -> str:
    """Returns a CSS color string based on risk score (higher = worse)."""
    if score >= 60:
        return "var(--red)"
    elif score >= 35:
        return "var(--amber)"
    return "var(--green)"

def trust_color(score: int) -> str:
    """Returns a CSS color string based on trust score (higher = better)."""
    if score >= 65:
        return "var(--green)"
    elif score >= 35:
        return "var(--amber)"
    return "var(--red)"


# ═══════════════════════════════════════════════════════════════
#  RENDER HELPERS
# ═══════════════════════════════════════════════════════════════

def render_bar(label: str, value: float, max_value: float, color: str):
    pct = min(int((value / max_value) * 100), 100) if max_value else 0
    val_display = int(value)
    st.markdown(f"""
    <div class="bar-wrap">
        <span class="bar-label">{label}</span>
        <div class="bar-track">
            <div class="bar-fill" style="width:{pct}%; background:{color};"></div>
        </div>
        <span class="bar-val">{val_display}</span>
    </div>
    """, unsafe_allow_html=True)


def render_ssl_check(check: dict):
    icon    = "✓" if check["passed"] else "✗"
    icon_col = "#34D399" if check["passed"] else "#F87171"
    pts_bg  = "var(--green-bg)" if check["passed"] else "rgba(255,255,255,0.04)"
    pts_col = "#6EE7B7" if check["passed"] else "var(--text-muted)"

    st.markdown(f"""
    <div class="ssl-check">
        <span class="ssl-icon" style="color:{icon_col};">{icon}</span>
        <div class="ssl-text">
            <div class="ssl-name">{check["label"]}</div>
            <div class="ssl-detail">{check["detail"]}</div>
        </div>
        <span class="ssl-pts" style="background:{pts_bg}; color:{pts_col};">
            +{check["earned"]}/{check["points"]}
        </span>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
#  STREAMLIT PAGE
# ═══════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Phishing Detector",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

set_bg_from_local("Bg.png")
inject_custom_css()

# ── Hero ────────────────────────────────────────────────────
st.markdown('<p class="hero-title">PHISHING DETECTOR</p>', unsafe_allow_html=True)
st.markdown('<p class="hero-sub">ML · Heuristic · SSL Certificate Analysis</p>', unsafe_allow_html=True)

# ── Input ───────────────────────────────────────────────────
url = st.text_input("URL to analyse", placeholder="https://accounts.google.com-login.top/verify")
analyze_clicked = st.button("⚡  Analyze URL")

# ── Divider ─────────────────────────────────────────────────
st.markdown("<hr style='border:none; border-top:1px solid rgba(255,255,255,0.07); margin: 1.5rem 0;'>",
            unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
#  ANALYSIS RESULTS
# ═══════════════════════════════════════════════════════════════

if analyze_clicked:
    if not url.strip():
        st.warning("Please enter a URL first.")
        st.stop()

    clean_url = url.strip()
    if not clean_url.startswith("http"):
        clean_url = "https://" + clean_url

    # ── Validate URL ─────────────────────────────────────────
    try:
        parsed_test = urlparse(clean_url)
        assert parsed_test.netloc
    except Exception:
        st.error("Could not parse the URL. Make sure it is a valid web address.")
        st.stop()

    # ── Run all three modules ─────────────────────────────────
    h_score, h_flags        = heuristic_score(clean_url)
    ssl_total, ssl_checks   = ssl_score(clean_url)

    ml_pred   = None
    ml_label  = "Model not loaded"
    if ML_AVAILABLE:
        feats    = extract_features_48(clean_url)
        ml_pred  = int(model.predict(feats)[0])
        ml_label = "PHISHING" if ml_pred == 1 else "LEGITIMATE"

    # ── Combined risk (weighted average) ─────────────────────
    #   heuristic risk  60 %
    #   SSL distrust    40 %  (inverted: 100 - ssl_total)
    ssl_risk       = 100 - ssl_total
    combined_risk  = int(h_score * 0.60 + ssl_risk * 0.40)

    # ── URL display ───────────────────────────────────────────
    st.markdown(f'<div class="url-display">{clean_url}</div>', unsafe_allow_html=True)

    # ── Verdict banner ────────────────────────────────────────
    if combined_risk >= 55:
        vclass  = "verdict-phishing"
        vtitle  = "⚠ Likely Phishing"
        vdesc   = "Multiple high-risk indicators detected. Do not enter credentials."
        vcolor  = "var(--red)"
    elif combined_risk >= 30:
        vclass  = "verdict-warn"
        vtitle  = "⚡ Suspicious URL"
        vdesc   = "Some risk factors found. Proceed only if you trust the source."
        vcolor  = "var(--amber)"
    else:
        vclass  = "verdict-safe"
        vtitle  = "✓ Likely Legitimate"
        vdesc   = "No major phishing indicators found."
        vcolor  = "var(--green)"

    st.markdown(f"""
    <div class="{vclass}">
        <div class="verdict-title" style="color:{vcolor};">{vtitle}</div>
        <div class="verdict-desc">{vdesc}</div>
    </div>
    """, unsafe_allow_html=True)

    # ── 3-metric row ──────────────────────────────────────────
    st.markdown(f"""
    <div class="metrics-row">
        <div class="metric-box">
            <div class="metric-label">Combined Risk</div>
            <div class="metric-value" style="color:{risk_color(combined_risk)};">{combined_risk}</div>
            <div class="metric-unit">out of 100</div>
        </div>
        <div class="metric-box">
            <div class="metric-label">Heuristic Risk</div>
            <div class="metric-value" style="color:{risk_color(h_score)};">{h_score}</div>
            <div class="metric-unit">out of 100</div>
        </div>
        <div class="metric-box">
            <div class="metric-label">SSL Trust</div>
            <div class="metric-value" style="color:{trust_color(ssl_total)};">{ssl_total}</div>
            <div class="metric-unit">out of 100</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════
    #  SECTION A — ML Model result
    # ════════════════════════════════════════════════════════
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">ML Model result</div>', unsafe_allow_html=True)

    if ML_AVAILABLE:
        badge_cls = "ml-badge-phish" if ml_pred == 1 else "ml-badge-legit"
        icon_ml   = "🔴" if ml_pred == 1 else "🟢"
        st.markdown(
            f'<span class="ml-badge {badge_cls}">{icon_ml} Model says: {ml_label}</span>',
            unsafe_allow_html=True
        )
        st.caption("Random Forest classifier trained on 48 URL-level features.")
    else:
        st.markdown('<span class="ml-badge ml-badge-na">⚠ model.pkl not found — heuristic only</span>',
                    unsafe_allow_html=True)
        st.caption("Place model.pkl in the same directory to enable ML predictions.")

    st.markdown('</div>', unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════
    #  SECTION B — SSL / Certificate analysis
    # ════════════════════════════════════════════════════════
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">SSL / Certificate trust analysis</div>',
                unsafe_allow_html=True)

    # progress bar for overall SSL score
    render_bar("Overall SSL trust score", ssl_total, 100, trust_color(ssl_total))
    st.markdown("<br>", unsafe_allow_html=True)

    for chk in ssl_checks:
        render_ssl_check(chk)

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption(
        "Note: This is a structural SSL analysis from URL anatomy. "
        "Full certificate chain validation (OCSP, expiry, issuer) requires a live TLS handshake "
        "and is not performed here."
    )
    st.markdown('</div>', unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════
    #  SECTION C — Heuristic analysis
    # ════════════════════════════════════════════════════════
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Heuristic analysis</div>', unsafe_allow_html=True)

    parsed_url = urlparse(clean_url)
    host_parts = parsed_url.netloc.lower().split(".")
    tld_val    = host_parts[-1] if host_parts else "—"
    host_ent   = entropy(parsed_url.netloc)

    render_bar("URL length",            len(clean_url),                    200,  risk_color(min(len(clean_url), 200)))
    render_bar("Subdomain depth",       len(host_parts) - 2,               6,    risk_color((len(host_parts) - 2) * 16))
    render_bar("Sensitive words found", sum(w in clean_url.lower() for w in SENSITIVE_WORDS), 8, risk_color(sum(w in clean_url.lower() for w in SENSITIVE_WORDS) * 12))
    render_bar("Dashes in hostname",    parsed_url.netloc.count("-"),      8,    risk_color(parsed_url.netloc.count("-") * 12))
    render_bar("Brand names embedded",  sum(b in clean_url.lower() for b in BRAND_NAMES), 4, risk_color(sum(b in clean_url.lower() for b in BRAND_NAMES) * 25))
    render_bar("Hostname entropy",      round(host_ent * 10),              55,   risk_color(int(host_ent * 10)))

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style="font-family:var(--mono); font-size:0.72rem; color:var(--text-muted); margin-bottom:0.6rem;">
        TLD: <span style="color:var(--text);">.{tld_val}</span>
        &nbsp;|&nbsp; Hostname length: <span style="color:var(--text);">{len(parsed_url.netloc)}</span>
        &nbsp;|&nbsp; Path length: <span style="color:var(--text);">{len(parsed_url.path)}</span>
        &nbsp;|&nbsp; Has query string: <span style="color:var(--text);">{'Yes' if parsed_url.query else 'No'}</span>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════
    #  SECTION D — Risk flags
    # ════════════════════════════════════════════════════════
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown(
        f'<div class="section-heading">Risk flags &nbsp;<span style="color:var(--text);">'
        f'({len(h_flags)} found)</span></div>',
        unsafe_allow_html=True
    )

    if h_flags:
        chips = "".join(f'<span class="flag-chip">{f}</span>' for f in h_flags)
        st.markdown(f'<div class="flags-wrap">{chips}</div>', unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="flags-wrap"><span class="flag-chip-ok">✓ No major flags detected</span></div>',
            unsafe_allow_html=True
        )

    st.markdown('</div>', unsafe_allow_html=True)


# ── Footer ───────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; margin-top:2rem;
            font-family:var(--mono); font-size:0.65rem; color:rgba(255,255,255,0.2);">
    ML · HEURISTIC · SSL — FOR EDUCATIONAL USE
</div>
""", unsafe_allow_html=True)

# streamlit run phishing_combined.py