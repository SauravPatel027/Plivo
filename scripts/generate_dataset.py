#!/usr/bin/env python3
"""
Utility to synthesize paired noisy/gold transcripts covering
emails, Indian currency formats, digit words, and punctuation.
"""
import json
import random
from pathlib import Path

random.seed(7)

BASE_DIR = Path(__file__).resolve().parents[1]
OUT_NOISY = BASE_DIR / "data" / "noisy_transcripts.jsonl"
OUT_GOLD = BASE_DIR / "data" / "gold.jsonl"

DIGIT_WORD = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}

BUYERS = [
    "Ansh", "Alok", "Ananya", "Richa", "Ashwin", "Varun", "Rupa", "Arnav",
    "Sania", "Mohan", "Lata", "Harini", "Pooja", "Chetan", "Yash", "Dev",
    "Ishita", "Jatin", "Kiran", "Bhavna", "Dhruv", "Raj", "Ravi", "Nitin",
    "Savita", "Swati", "Tarun", "Vikram", "Veena", "Gaurav", "Jyoti", "Meera",
    "Neeraj", "Latika", "Smita", "Shruti", "Neha", "Ridhi", "Aarav", "Anika",
]

AGENTS = [
    "Harish", "Siddharth", "Sunita", "Sakshi", "Lakshmi", "Prakash",
    "Ramesh", "Kavita", "Anand", "Kunal", "Bhavesh", "Divya", "Geeta",
    "Irfan", "Jaya", "Laxman", "Mahesh", "Nisha", "Omkar", "Preeti",
    "Rahul", "Saloni", "Tara", "Udit", "Vani", "Wasim", "Yogesh", "Zara",
]

LAST_NAMES = [
    "Mehta", "Patel", "Sharma", "Rao", "Reddy", "Menon", "Banerjee", "Iyer",
    "Kapoor", "Fernandes", "Ghosh", "Kulkarni", "Saxena", "Bose", "Das",
    "Varma", "Gupta", "Jain", "Chawla", "Pandey",
]

DOMAINS = ["gmail", "outlook", "yahoo", "hotmail", "live", "icloud", "protonmail"]
TLDS = ["com", "in", "co.in", "org", "net"]
ITEMS = [
    "air fryer", "mixer", "gaming chair", "sofa set", "study table",
    "phone bundle", "laptop bag", "coffee grinder", "washing machine",
    "smartwatch", "bluetooth speaker", "camera lens", "air cooler",
    "cookware set", "robot vacuum", "office desk", "headset",
]

TEMPLATES = ("offer", "counter", "question", "final")


def indian_group(num: int) -> str:
    s = str(num)
    if len(s) <= 3:
        return s
    last3 = s[-3:]
    rest = s[:-3]
    parts = []
    while len(rest) > 2:
        parts.insert(0, rest[-2:])
        rest = rest[:-2]
    if rest:
        parts.insert(0, rest)
    return ",".join(parts + [last3])


def spelled_digits(n: int) -> str:
    digits = list(str(n))
    style = random.choice(["plain", "double", "mix"])
    out = []
    i = 0
    while i < len(digits):
        d = digits[i]
        run = 1
        while style != "plain" and i + run < len(digits) and digits[i + run] == d and run < 3:
            run += 1
        if run == 2:
            out.append("double " + DIGIT_WORD[d])
            i += 2
        elif run == 3:
            out.append("triple " + DIGIT_WORD[d])
            i += 3
        else:
            out.append(DIGIT_WORD[d])
            i += 1
    if style == "mix":
        # mix digits and numerals to mimic ASR drift
        digits_text = " ".join(out)
        return f"{digits_text} {n}"
    return " ".join(out)


def corrupt_email(local: str, domain: str, tld: str) -> str:
    base = f"{local}@{domain}.{tld}"
    style = random.choice(["no_dots", "dot_words", "space", "clean", "split_domain"])
    email = base
    if style == "no_dots":
        email = email.replace(".", "")
        email = email.replace(f"{domain}{tld}", f"{domain}{tld}".replace(".", ""))
    elif style == "dot_words":
        email = base.replace("@", " at ").replace(".", " dot ")
    elif style == "space":
        email = base.replace("@", " @ ").replace(".", " . ")
    elif style == "split_domain":
        email = base.replace(domain, " ".join([domain[:3], domain[3:]]))
        email = email.replace(".", " dot ")
    return email


def make_record(idx: int):
    buyer = BUYERS[idx % len(BUYERS)]
    agent = AGENTS[idx % len(AGENTS)]
    last = LAST_NAMES[idx % len(LAST_NAMES)]
    domain = random.choice(DOMAINS)
    tld = random.choice(TLDS)
    local = f"{agent.lower()}.{last.lower()}"
    email_gold = f"{local}@{domain}.{tld}"
    email_noisy = corrupt_email(local, domain, tld)
    item = random.choice(ITEMS)
    offer = random.randint(850, 150000)
    list_price = offer + random.choice([100, 150, 200, 500, 750, 1000, 2500, 5000, 7500, 10000])
    quantity = random.choice([1, 1, 1, 2, 3, 5])
    template = random.choice(TEMPLATES)
    offer_words = spelled_digits(offer)
    list_words = str(list_price)
    rupee_word = random.choice(["rupees", "rs", "₹"])

    if template == "offer":
        noisy = (
            f"{buyer} I'm offering {offer_words} for this {item} listed at {rupee_word} {list_words} "
            f"please confirm by email {email_noisy}"
        )
        gold = (
            f"{buyer}, I'm offering ₹{indian_group(offer)} for this {item}, listed at ₹{indian_group(list_price)}. "
            f"Please confirm by email: {email_gold}."
        )
    elif template == "counter":
        noisy = (
            f"counter offer from {agent.lower()} {rupee_word} {offer} current price {rupee_word} {list_price} "
            f"reply at {email_noisy}"
        )
        gold = (
            f"Counter-offer from {agent}: ₹{indian_group(offer)}. Current price ₹{indian_group(list_price)}. "
            f"Reply at {email_gold}."
        )
    elif template == "question":
        noisy = (
            f"hi {buyer} this is {agent.lower()} can you do {offer_words} instead of {rupee_word} {list_price} "
            f"email me at {email_noisy}"
        )
        gold = (
            f"Hi {buyer}, this is {agent}. Can you do ₹{indian_group(offer)} instead of ₹{indian_group(list_price)}? "
            f"Email me at {email_gold}."
        )
    else:
        noisy = (
            f"hello {buyer} final offer is {rupee_word} {offer} for quantity {quantity} reach me at {email_noisy}"
        )
        gold = (
            f"Hello {buyer} — final offer is ₹{indian_group(offer)} for quantity {quantity}. "
            f"Reach me at {email_gold}."
        )
    return noisy, gold


def main():
    noisy_rows = []
    gold_rows = []
    for idx in range(80):
        noisy, gold = make_record(idx)
        noisy_rows.append({"id": idx, "text": noisy})
        gold_rows.append({"id": idx, "text": gold})

    OUT_NOISY.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in noisy_rows) + "\n", encoding="utf-8")
    OUT_GOLD.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in gold_rows) + "\n", encoding="utf-8")
    print(f"Wrote {len(noisy_rows)} noisy and {len(gold_rows)} gold rows.")


if __name__ == "__main__":
    main()
