import json
import re
from pathlib import Path
from typing import List
from rapidfuzz import process, fuzz

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MISSPELL_MAP = {}
if (DATA_DIR / "misspell_map.json").exists():
    with open(DATA_DIR / "misspell_map.json", "r", encoding="utf-8") as f:
        MISSPELL_MAP = json.load(f)

# normalisations that keep latency minimal but cover most ASR artifacts
EMAIL_TOKEN_PATTERNS = [
    (r'\b(dot|period)\b', '.'),
    (r'\b(dash|hyphen)\b', '-'),
    (r'\b(underscore|under\s?score)\b', '_'),
]

EMAIL_TLD_FIXES = {
    "com": ".com",
    "in": ".in",
    "org": ".org",
    "net": ".net",
    "co": ".co",
    "coin": ".co.in",
}

EMAIL_CHUNK_RE = re.compile(r'\b[A-Za-z0-9\.\-_+]+@[A-Za-z0-9\.\-_]+\b', re.IGNORECASE)
AT_STOPWORDS = {
    "me", "us", "him", "her", "them", "you", "ya", "customer", "buyer",
    "seller", "team", "office", "please", "kindly", "contact", "reach",
    "reply", "call", "ping", "hello", "hi", "dear", "folks"
}
KNOWN_EMAIL_DOMAINS = [
    "gmail", "yahoo", "hotmail", "outlook", "live", "icloud", "protonmail",
    "rediff", "gmx", "me", "gov", "bharat", "india", "pm"
]

NUM_WORD = {
    'zero': '0', 'oh': '0',
    'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5',
    'six': '6', 'seven': '7', 'eight': '8', 'nine': '9'
}

CURRENCY_TOKEN = r'(?:₹|rs\.?|rs|rupees|rupee|inr)'


def apply_misspell_map(text: str) -> str:
    out = text
    for wrong, right in MISSPELL_MAP.items():
        out = re.sub(re.escape(wrong), right, out, flags=re.IGNORECASE)
    return out


def collapse_spelled_letter_tokens(tokens: List[str]) -> List[str]:
    out = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if len(tok) == 1 and tok.isalnum():
            j = i
            chunk = []
            while j < len(tokens) and len(tokens[j]) == 1 and tokens[j].isalnum() and len(chunk) < 12:
                chunk.append(tokens[j])
                j += 1
            if len(chunk) >= 2:
                out.append(''.join(chunk))
                i = j
                continue
        out.append(tok)
        i += 1
    return out


def _should_convert_at(prev_tok: str, next_tok: str) -> bool:
    if not prev_tok or not next_tok:
        return False
    prev = re.sub(r'[^a-z0-9]', '', prev_tok.lower())
    nxt = re.sub(r'[^a-z0-9]', '', next_tok.lower())
    if not prev or not nxt:
        return False
    if prev in AT_STOPWORDS:
        return False
    if nxt in AT_STOPWORDS:
        return False
    if any(dom in nxt for dom in KNOWN_EMAIL_DOMAINS):
        return True
    if 'mail' in nxt or 'com' in nxt or 'net' in nxt or 'org' in nxt:
        return True
    if len(nxt) >= 4 and nxt.isalpha():
        return True
    return False


def _insert_at_symbols(tokens: List[str]) -> List[str]:
    out = tokens[:]
    for i, tok in enumerate(out):
        low = tok.lower()
        if low in ('at', '@', '(at)'):
            prev_tok = out[i-1] if i > 0 else ''
            next_tok = out[i+1] if i+1 < len(out) else ''
            if _should_convert_at(prev_tok, next_tok):
                out[i] = '@'
    return out


def normalize_email_tokens(s: str) -> str:
    tokens = collapse_spelled_letter_tokens(s.split())
    tokens = _insert_at_symbols(tokens)
    s2 = ' '.join(tokens)
    for pat, rep in EMAIL_TOKEN_PATTERNS:
        s2 = re.sub(pat, rep, s2, flags=re.IGNORECASE)
    # fix collapsed domains like yahoo.in -> yahooin
    for raw, proper in EMAIL_TLD_FIXES.items():
        s2 = re.sub(rf'@([a-z0-9]+){raw}\b', lambda m, suffix=proper: '@' + m.group(1) + suffix, s2, flags=re.IGNORECASE)
    s2 = re.sub(r'\.coin\b', '.co.in', s2, flags=re.IGNORECASE)
    # remove stray whitespace within detected email chunks to join pieces like "gmail com"
    s2 = EMAIL_CHUNK_RE.sub(lambda m: re.sub(r'\s+', '', m.group(0)), s2)
    # final pass to strip spaces around separators only when inside email tokens
    s2 = re.sub(r'(?<=\w)\s*@\s*(?=\w)', '@', s2)
    s2 = re.sub(r'(?<=\w)\s*\.\s*(?=\w)', '.', s2)
    return s2


def _consume_digit_tokens(tokens: List[str], start: int) -> (str, int):
    digits = []
    i = start
    while i < len(tokens):
        tok = tokens[i].lower()
        if tok in ('double', 'triple') and i + 1 < len(tokens):
            mult = 2 if tok == 'double' else 3
            nxt = tokens[i + 1].lower()
            if nxt in NUM_WORD:
                digits.extend(NUM_WORD[nxt] * mult)
                i += 2
                continue
        if tok in NUM_WORD:
            digits.append(NUM_WORD[tok])
            i += 1
            continue
        if tok.isdigit():
            digits.extend(list(tok))
            i += 1
            continue
        break
    return ''.join(digits), i


def normalize_numbers_spoken(s: str) -> str:
    tokens = s.split()
    out = []
    i = 0
    while i < len(tokens):
        digits, j = _consume_digit_tokens(tokens, i)
        if len(digits) >= 2:
            out.append(digits)
            i = j
        else:
            out.append(tokens[i])
            i += 1
    return ' '.join(out)


def indian_group(num: int) -> str:
    x = str(num)
    if len(x) <= 3:
        return x
    last3 = x[-3:]
    rest = x[:-3]
    parts = []
    while len(rest) > 2:
        parts.insert(0, rest[-2:])
        rest = rest[:-2]
    if rest:
        parts.insert(0, rest)
    return ','.join(parts + [last3])


def _currency_repl(m):
    raw = re.sub(r'[^0-9]', '', m.group('amount'))
    if not raw:
        return m.group(0)
    return '₹' + indian_group(int(raw))


def normalize_currency(s: str) -> str:
    s = re.sub(rf'\b{CURRENCY_TOKEN}\s*(?P<amount>[0-9][0-9,\.]*)', _currency_repl, s, flags=re.IGNORECASE)
    s = re.sub(r'₹\s*(?P<amount>[0-9][0-9,\.]*)', _currency_repl, s)
    return s


def correct_names_with_lexicon(s: str, names_lex: List[str], threshold: int = 88) -> str:
    cache = {}
    tokens = s.split()
    out = []
    for t in tokens:
        key = t.lower()
        if key not in cache:
            best = process.extractOne(t, names_lex, scorer=fuzz.ratio)
            cache[key] = best[0] if best and best[1] >= threshold else t
        out.append(cache[key])
    return ' '.join(out)


def _apply_pipeline(text: str, names_lex: List[str], use_names: bool = True) -> str:
    t = apply_misspell_map(text)
    t = normalize_email_tokens(t)
    t = normalize_numbers_spoken(t)
    t = normalize_currency(t)
    if use_names:
        t = correct_names_with_lexicon(t, names_lex)
    return t


def _unique(seq: List[str], limit: int = 4) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in seq:
        if item not in seen:
            seen.add(item)
            out.append(item)
        if len(out) >= limit:
            break
    return out


def generate_candidates(text: str, names_lex: List[str]) -> List[str]:
    # Build a small but diverse candidate set to keep latency in check
    candidates = [
        _apply_pipeline(text, names_lex, use_names=True),
        _apply_pipeline(text, names_lex, use_names=False),
        correct_names_with_lexicon(normalize_email_tokens(text), names_lex),
        normalize_currency(normalize_numbers_spoken(text)),
        correct_names_with_lexicon(text, names_lex),
        text
    ]
    return _unique(candidates)
