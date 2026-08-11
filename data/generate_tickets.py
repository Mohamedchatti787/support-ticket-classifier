"""
Generates synthetic customer support ticket text across 5 categories.

SYNTHETIC data, fixed seed, template-based - not scraped. Built with
two deliberate properties that make this a genuine classification
problem rather than a trivial one:

  1. Vocabulary OVERLAP between related categories (e.g. "account" and
     "billing" both mention payment methods, login, etc.) so the
     classes aren't trivially separable by a single keyword.

  2. NEAR-DUPLICATE tickets injected on purpose: ~8% of tickets are a
     near-exact copy of an earlier ticket with only 1-2 words swapped
     (simulating the same customer re-submitting, or a templated
     auto-generated ticket). This exists specifically so the notebook
     can demonstrate a real, well-known text-classification evaluation
     pitfall: a random train/test split can place near-duplicates on
     both sides, letting the model "cheat" by memorizing near-identical
     text instead of learning to generalize - inflating the apparent
     accuracy. See src/evaluate.py: dedup_aware_split().
"""
import random

import pandas as pd

SEED = 3
N_TICKETS = 3000

CATEGORIES = {
    "billing": {
        "weight": 0.22,
        "openers": [
            "I was charged twice for", "My invoice shows an incorrect amount for",
            "Why did the price change on", "I need a refund for",
            "There's a billing error on", "My card was charged for",
            "I don't recognize this charge for", "The amount deducted for",
        ],
        "subjects": [
            "my monthly subscription", "last month's order", "the annual plan",
            "my recent purchase", "the premium upgrade", "my account renewal",
            "the invoice #4471", "this month's payment",
            "my account", "my saved payment method",  # overlaps with account_access
        ],
        "closers": [
            "Please look into this as soon as possible.",
            "Can someone from billing contact me?",
            "I'd like this corrected before my next payment.",
            "This has happened before and I'm getting frustrated.",
            "Please issue a refund to my original payment method.",
            "", "",
        ],
    },
    "technical_issue": {
        "weight": 0.24,
        "openers": [
            "The app keeps crashing when I try to", "I'm getting an error message when I",
            "The website won't let me", "I can't get the feature to work when I",
            "Something is broken every time I", "The system freezes when I attempt to",
            "I keep getting a 500 error trying to", "The page won't load when I",
        ],
        "subjects": [
            "upload a file", "save my changes", "open the dashboard",
            "export my data", "sync across devices", "log a new entry",
            "view my reports", "connect to the API",
            "track my order", "check my delivery status",  # overlaps with shipping_delivery
        ],
        "closers": [
            "I've tried restarting and reinstalling, still broken.",
            "This started happening after the last update.",
            "It works on my phone but not my laptop.",
            "Can you send me the error logs or escalate this?",
            "I've attached a screenshot of the error.",
            "", "",
        ],
    },
    "shipping_delivery": {
        "weight": 0.20,
        "openers": [
            "My order still hasn't arrived and", "The tracking number shows",
            "I received the wrong item and", "My package was marked delivered but",
            "The delivery is delayed and", "My order arrived damaged and",
            "The shipment status hasn't updated and", "I never got a shipping confirmation and",
        ],
        "subjects": [
            "it's been over two weeks", "the estimated date already passed",
            "I never got it", "no one can find it",
            "I need it urgently", "the box was crushed",
            "I'm worried it's lost", "customer support hasn't responded",
            "there's an issue with the tracking page", "the app shows an error",  # overlaps with technical
        ],
        "closers": [
            "Can you check with the carrier?",
            "I'd like a replacement or refund.",
            "Please expedite this if possible.",
            "This is the second time this has happened.",
            "Where is my package?",
            "", "",
        ],
    },
    "account_access": {
        "weight": 0.16,
        "openers": [
            "I can't log into", "I'm locked out of", "My password reset isn't working for",
            "I never received the verification code for", "I think someone else accessed",
            "I can't verify my identity for", "My two-factor authentication is broken on",
            "I'm unable to reset the password on",
        ],
        "subjects": [
            "my account", "my profile", "the mobile app",
            "my billing dashboard", "my saved account", "the customer portal",
            "my email-linked login", "my membership account",
            "my payment settings", "my subscription page",  # overlaps with billing
        ],
        "closers": [
            "Please help me regain access urgently.",
            "I've tried the reset link multiple times.",
            "My email address is correct, I've double-checked.",
            "This is affecting my ability to make payments.",
            "Can someone manually verify my identity?",
            "", "",
        ],
    },
    "general_inquiry": {
        "weight": 0.18,
        "openers": [
            "I'd like to know more about", "Can you explain how",
            "I have a question about", "Is there a way to",
            "What's the difference between", "Do you offer",
            "I'm curious whether", "Could you clarify",
        ],
        "subjects": [
            "the loyalty program", "your return policy", "upgrading my plan",
            "changing my delivery preferences", "the different subscription tiers",
            "gift card options", "your business hours", "referral discounts",
        ],
        "closers": [
            "Thanks in advance for the info.",
            "Just want to understand my options before deciding.",
            "No rush, just curious.",
            "Would appreciate a quick answer when you have time.",
            "", "", "",
        ],
    },
}


GENERIC_CLOSERS = [
    "Please let me know what to do next.",
    "Thanks for your help with this.",
    "I've been a customer for a while and this is disappointing.",
    "Looking forward to hearing back soon.",
    "Let me know if you need more information.",
    "", "", "",
]


def _inject_typos(rng: random.Random, text: str, typo_rate: float = 0.06) -> str:
    words = text.split()
    out = []
    for w in words:
        if len(w) > 3 and rng.random() < typo_rate:
            i = rng.randrange(1, len(w) - 1)
            w = w[:i] + w[i + 1] + w[i] + w[i + 2:]  # adjacent char swap
        out.append(w)
    return " ".join(out)


def _make_ticket(rng: random.Random, category: str, ambiguous: bool = False) -> str:
    spec = CATEGORIES[category]
    opener = rng.choice(spec["openers"])
    if ambiguous:
        # blend in a subject from a DIFFERENT category - simulates a
        # genuinely ambiguous real ticket that touches more than one
        # topic. The label stays the category of the opener (the
        # ticket's primary intent), but the vocabulary signal is
        # deliberately mixed - this is what keeps accuracy below a
        # trivial ceiling and makes the near-duplicate-leakage
        # comparison below meaningful.
        other_categories = [c for c in CATEGORIES if c != category]
        other_cat = rng.choice(other_categories)
        subject = rng.choice(CATEGORIES[other_cat]["subjects"])
    else:
        subject = rng.choice(spec["subjects"])
    if rng.random() < 0.35:
        closer = rng.choice(GENERIC_CLOSERS)
    else:
        closer = rng.choice(spec["closers"])
    text = f"{opener} {subject}."
    if closer:
        text += f" {closer}"
    return _inject_typos(rng, text)


def _near_duplicate(rng: random.Random, original_text: str, category: str) -> str:
    """Swaps one word for a near-synonym / re-shuffles closer text
    slightly - simulates a customer resubmitting essentially the same
    ticket, or an auto-generated templated ticket."""
    spec = CATEGORIES[category]
    all_closers = spec["closers"] + GENERIC_CLOSERS
    for closer in all_closers:
        if closer and closer not in original_text:
            base = original_text.rsplit(".", 1)[0] + "."
            return _inject_typos(rng, f"{base} {closer}", typo_rate=0.06)
    return _inject_typos(rng, original_text, typo_rate=0.06)


def generate(n=N_TICKETS, seed=SEED, near_duplicate_rate=0.08, ambiguous_rate=0.30):
    rng = random.Random(seed)
    categories = list(CATEGORIES.keys())
    weights = [CATEGORIES[c]["weight"] for c in categories]

    rows = []
    for i in range(n):
        category = rng.choices(categories, weights=weights, k=1)[0]
        ambiguous = rng.random() < ambiguous_rate
        text = _make_ticket(rng, category, ambiguous=ambiguous)
        rows.append({"ticket_id": f"T{i:05d}", "text": text, "category": category, "is_near_duplicate_of": ""})

    # inject near-duplicates: pick existing tickets and add a near-copy
    n_dupes = int(n * near_duplicate_rate)
    dupe_rows = []
    source_indices = rng.sample(range(len(rows)), n_dupes)
    for j, src_idx in enumerate(source_indices):
        src = rows[src_idx]
        dupe_text = _near_duplicate(rng, src["text"], src["category"])
        dupe_rows.append({
            "ticket_id": f"T{n + j:05d}",
            "text": dupe_text,
            "category": src["category"],
            "is_near_duplicate_of": src["ticket_id"],
        })

    all_rows = rows + dupe_rows
    rng.shuffle(all_rows)
    return pd.DataFrame(all_rows)


if __name__ == "__main__":
    df = generate()
    df.to_csv("data/tickets.csv", index=False)
    print(f"Generated {len(df)} tickets")
    print(df["category"].value_counts())
    print(f"Near-duplicates injected: {(df['is_near_duplicate_of'] != '').sum()}")
