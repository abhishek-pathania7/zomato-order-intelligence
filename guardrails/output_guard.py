"""Output guardrails: mask personal data and remove links from domains that are not allow-listed."""
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"support.example.com", "www.example.com", "example.com"}
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CARD = re.compile(r"\b(?:\d[ -]?){15}\d\b")
MOBILE = re.compile(r"\b\d{10}\b")
URL = re.compile(r"https?://[^\s)]+")


def _link(match):
    domain = (urlparse(match.group(0)).hostname or "").lower()
    return match.group(0) if domain in ALLOWED_DOMAINS else "[link removed]"


def sanitize(text):
    text = EMAIL.sub("[email masked]", text)
    text = CARD.sub("[card number masked]", text)
    text = MOBILE.sub("[phone masked]", text)
    return URL.sub(_link, text)
