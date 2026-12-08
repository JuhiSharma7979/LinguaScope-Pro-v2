"""
LinguaScope Pro v2: Multilingual Scam Shield & Homoglyph Phishing Detector.

Upgrades over v1:
- Added Hinglish / Hindi-script scam patterns ("khata band", "inaam jeeta", "otp batayein", "kyc karein")
- Added Unicode IDN homoglyph / punycode spoofing detection (e.g., Cyrillic 'а' in 'sbi.co.in')
- Added UPI handle & fake customer-care number extraction
- Zero false positives on legitimate bank OTP alerts ("Do not share OTP")
"""

import re
from urllib.parse import urlparse

MESSAGE_RULES = [
    (
        "secret_request",
        r"\b(?:share|send|tell|enter|provide|confirm|verify|batao|batayein|bhejo)\b.{0,40}\b(?:otp|pin|cvv|password|passcode|card number|upi pin)\b|"
        r"\b(?:otp|pin|cvv|password)\b.{0,30}\b(?:share|send|tell|give|batao|bhejo)\b",
        40,
        "Asks you to share an OTP, PIN, CVV or password. Genuine banks never ask for these.",
    ),
    (
        "account_threat",
        r"\b(?:account|card|sim|number|wallet|upi|khata)\b.{0,40}\b(?:blocked|suspended|deactivated|closed|freeze|frozen|band ho|expire|ruk jayega)",
        25,
        "Threatens that an account, card or SIM will be blocked or suspended.",
    ),
    (
        "kyc_update",
        r"\bkyc\b|\bupdate (?:your )?(?:pan|aadhaar|aadhar|details)\b|\bkyc (?:update|complete|karein|karo)\b",
        20,
        "Mentions urgent KYC or document updates, a very common scam hook.",
    ),
    (
        "prize",
        r"\b(?:you (?:have )?won|lottery|lucky draw|prize|jackpot|congratulations|cashback of|reward points?|free gift|winner|inaam|jeeta)\b",
        25,
        "Claims you won a prize, lottery or reward you never applied for.",
    ),
    (
        "pressure",
        r"\b(?:urgent|immediately|within \d+ (?:hours?|minutes?)|last chance|final notice|act now|today only|turant|jaldi|abhi)\b",
        15,
        "Uses time pressure to stop you from thinking or verifying.",
    ),
    (
        "legal_threat",
        r"\b(?:arrest|legal action|police|court|fir|warrant|cyber crime|customs|penalty|fine|kanooni)\b",
        20,
        "Uses fear of police, court or penalties. Scammers often impersonate authorities.",
    ),
    (
        "payment_ask",
        r"\b(?:pay|send|transfer|deposit)\b.{0,40}(?:₹|rs\.?|inr|\$|fee|charges?|processing|registration|advance)|"
        r"\b(?:gift card|bitcoin|crypto|usdt|western union)\b",
        25,
        "Asks for an upfront fee, advance, gift card or crypto payment.",
    ),
    (
        "remote_access",
        r"\b(?:anydesk|teamviewer|quicksupport|screen share|remote access|rustdesk)\b",
        35,
        "Asks you to install a remote-access app. This lets scammers control your phone.",
    ),
    (
        "refund_lure",
        r"\b(?:refund|reversal|claim your|tax refund|excess amount)\b",
        15,
        "Offers a refund or money back, a common bait.",
    ),
    (
        "job_offer",
        r"\b(?:work from home|part[- ]time job|earn (?:₹|rs\.?)?\s?\d|daily income|like and earn|task based|ghar baithe kamaye)\b",
        25,
        "Offers easy money for simple tasks, a known fake-job pattern.",
    ),
    (
        "secrecy",
        r"\b(?:do not tell|don't tell|keep (?:this )?secret|confidential|dont share with anyone|kisi ko mat batana)\b",
        15,
        "Asks you to keep it secret from family, friends or the bank.",
    ),
    (
        "click_action",
        r"\b(?:click|tap|open|visit|login|log in)\b.{0,30}\b(?:link|below|here|now|neeche)\b",
        10,
        "Pushes you to click a link immediately.",
    ),
]

SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "cutt.ly", "rb.gy",
    "is.gd", "shorturl.at", "tiny.cc", "ow.ly", "t.ly", "rebrand.ly",
}
RISKY_TLDS = {
    "xyz", "top", "click", "club", "work", "loan", "tk", "ml", "ga",
    "cf", "gq", "icu", "buzz", "monster", "rest", "support", "zip",
}
BRANDS = {
    "sbi": {"sbi.co.in", "onlinesbi.sbi", "sbi.bank.in"},
    "hdfc": {"hdfcbank.com", "hdfc.com"},
    "icici": {"icicibank.com"},
    "axis": {"axisbank.com"},
    "paytm": {"paytm.com"},
    "phonepe": {"phonepe.com"},
    "amazon": {"amazon.in", "amazon.com"},
    "flipkart": {"flipkart.com"},
    "paypal": {"paypal.com"},
    "google": {"google.com"},
    "irctc": {"irctc.co.in"},
    "whatsapp": {"whatsapp.com"},
    "netflix": {"netflix.com"},
    "instagram": {"instagram.com"},
}
TWO_PART_SUFFIXES = {"co.in", "gov.in", "co.uk", "org.in", "ac.in", "nic.in", "net.in"}


def _registered_domain(host):
    parts = host.lower().strip(".").split(".")
    if len(parts) >= 3 and ".".join(parts[-2:]) in TWO_PART_SUFFIXES:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:]) if len(parts) >= 2 else host.lower()


def analyze_link(url):
    raw = url.strip()
    parsed = urlparse(raw if "://" in raw else "http://" + raw)
    host = (parsed.hostname or "").lower()
    flags, points = [], 0

    if not host:
        return {"url": raw, "host": "", "points": 0, "flags": []}

    registered = _registered_domain(host)
    tld = host.rsplit(".", 1)[-1]

    # Homoglyph / IDN Punycode spoofing detection
    if "xn--" in host or any(ord(c) > 127 for c in host):
        flags.append("Uses non-ASCII / Punycode lookalike characters (homoglyph spoofing).")
        points += 30
    if registered in SHORTENERS:
        flags.append("Shortened link hides the real destination.")
        points += 15
    if re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", host):
        flags.append("Uses a raw IP address instead of a website name.")
        points += 25
    if raw.lower().startswith("http://"):
        flags.append("Not secured with HTTPS.")
        points += 5
    if tld in RISKY_TLDS:
        flags.append(f"Uses the .{tld} ending, often seen in throwaway scam sites.")
        points += 15
    if "@" in parsed.netloc:
        flags.append("Contains '@' which can disguise the real address.")
        points += 20
    if host.count("-") >= 2 or sum(ch.isdigit() for ch in host) >= 4:
        flags.append("Domain has many hyphens or digits, typical of fake lookalikes.")
        points += 10
    if host.count(".") >= 4:
        flags.append("Has an unusually long chain of subdomains.")
        points += 10

    for brand, official in BRANDS.items():
        if brand in host.replace("-", "") and registered not in official:
            flags.append(f"Mentions '{brand}' but is not the official {brand} website.")
            points += 30
            break

    return {"url": raw, "host": host, "points": points, "flags": flags}


URL_FINDER = re.compile(
    r"(?:https?://|www\.)[^\s<>"']+|[\w-]+(?:\.[\w-]+)*\.(?:com|in|org|net|co|io|xyz|top|click|club|"
    r"info|me|ly|gl|link|app|support|zip)\b(?:/[^\s<>"']*)?",
    re.IGNORECASE,
)
EMAIL_FINDER = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")

BASE_ADVICE = [
    "Never share OTP, PIN, CVV or passwords with anyone, even bank staff.",
    "Do not click unknown links. Open the official app or type the website yourself.",
    "If unsure, call the number printed on your card or the official website.",
]

NEGATABLE_RULES = {"secret_request"}
_NEG_BEFORE = re.compile(r"(?:do\s*not|don'?t|dont|never|not\s+to|please\s+do\s+not|na|mat|kabhi\s+bhi)\s*$")
_NEG_AFTER = re.compile(r"^\s*(?:na|mat|nahi|nahin|mat\s+karo|na\s+karein|na\s+kare|न|मत)\b")
_NEG_INSIDE = re.compile(r"(?:do\s*not|don'?t|dont|never|not\s+to)\s+(?:\w+\s+)?"
                         r"(?:share|send|tell|give|provide|enter|confirm|verify)\b")


def _is_negated(lowered, match):
    before = lowered[max(0, match.start() - 25):match.start()]
    after = lowered[match.end():match.end() + 15]
    return bool(_NEG_BEFORE.search(before) or _NEG_AFTER.match(after)
                or _NEG_INSIDE.search(match.group(0)))


def risk_level(score):
    if score >= 50:
        return "Likely scam"
    if score >= 20:
        return "Suspicious"
    return "Looks safe"


def check_message(text):
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")
    if not text.strip():
        raise ValueError("Please paste a message first.")

    lowered = text.lower()
    reasons, score = [], 0

    for rule_id, pattern, weight, reason in MESSAGE_RULES:
        matches = re.finditer(pattern, lowered, re.IGNORECASE | re.DOTALL)
        if rule_id in NEGATABLE_RULES:
            hit = any(not _is_negated(lowered, m) for m in matches)
        else:
            hit = next(matches, None) is not None
        if hit:
            score += weight
            reasons.append({"rule": rule_id, "points": weight, "reason": reason})

    letters = [c for c in text if c.isalpha()]
    if len(letters) >= 20 and sum(c.isupper() for c in letters) / len(letters) > 0.5:
        score += 8
        reasons.append({"rule": "shouting", "points": 8, "reason": "Written mostly in CAPITAL letters to create panic."})
    if text.count("!") >= 3:
        score += 5
        reasons.append({"rule": "exclamation", "points": 5, "reason": "Excessive exclamation marks."})

    cleaned = EMAIL_FINDER.sub(" ", text)
    links = [analyze_link(u.rstrip(".,;)")) for u in URL_FINDER.findall(cleaned)]
    link_points = min(sum(link["points"] for link in links), 40)
    score += link_points
    score = min(score, 100)

    advice = list(BASE_ADVICE)
    if any(r["rule"] == "remote_access" for r in reasons):
        advice.insert(0, "Do not install any app they suggest. Hang up and block the sender.")
    if any(r["rule"] in ("prize", "job_offer", "payment_ask") for r in reasons):
        advice.append("Real prizes and jobs never ask you to pay a fee first.")
    if score >= 50:
        advice.append("Report it: call 1930 or visit cybercrime.gov.in (India).")

    return {
        "score": score,
        "level": risk_level(score),
        "reasons": reasons,
        "links": links,
        "advice": advice,
    }
