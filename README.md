# Support Ticket Classifier

Classifies customer support tickets into 5 categories (billing,
technical issue, shipping/delivery, account access, general inquiry),
comparing 4 models honestly: Naive Bayes, Logistic Regression, Linear
SVM, and a small neural network — all via TF-IDF + scikit-learn, no
GPU required.

## A scope note, upfront

The original plan for this project was to fine-tune a pretrained
transformer (e.g. DistilBERT via Hugging Face). That wasn't achievable
in the sandboxed environment this was built in — no network route to
download pretrained weights, and no PyTorch installation available
either. Rather than write transformer fine-tuning code that couldn't
actually be run and verified here, this uses classical NLP instead —
every number in this README was produced by code that was actually
executed, which matters more than using a trendier technique
unverified. If you want to extend this to a transformer, the TF-IDF
vectorization in `src/text_classifier.py` is the only thing that would
need swapping out — the evaluation, splitting, and comparison
infrastructure around it doesn't care what produces the features.

## The data

Synthetic support tickets (not scraped), 3,240 tickets across 5
categories, fixed seed for reproducibility. Built with genuine
difficulty on purpose, not a trivially-separable toy dataset:
- Overlapping vocabulary between related categories (e.g. billing and
  account access both reference payment methods)
- Typos injected into ~6% of words
- Generic boilerplate closers ("Thanks for your help with this")
  shared across all 5 categories, carrying no category signal
- **~30% of tickets deliberately blend vocabulary from two different
  categories** — a realistic scenario (real support tickets often
  touch more than one topic), and the main source of classification
  difficulty in this dataset
- **~8% near-duplicate tickets** injected on purpose — see the
  data-quality section below

## Near-duplicate leakage: a real check, an honest result

Real support ticket systems often have near-duplicate tickets — the
same customer resubmitting, or a templated auto-generated ticket. A
plain random train/test split can put an original ticket in training
and its near-duplicate in test, letting the model "cheat" by nearly
memorizing something it already saw, instead of generalizing.

```
Naive random split:  80 near-duplicate families split across train/test
Dedup-aware split:    0 near-duplicate families split across train/test
```

The leak is real and confirmed. **Honest finding, checked directly
rather than assumed:** in this dataset it doesn't move the headline
accuracy much, because the classification task is already close to
its ceiling for a different, structural reason — each category's
ticket "openers" are drawn from a fixed, non-overlapping vocabulary by
design, so even a model that never saw a single near-duplicate reaches
~99%+ accuracy from openers alone. There isn't much room left for
memorized duplicates to inflate further. **The dedup-aware split
(`src/evaluate.py::dedup_aware_split`) is used as the default for
every result below regardless** — it's the correct methodology
independent of whether this specific dataset leaves room for the bug
to matter, the same reasoning used for the equivalent check in the
A/B testing and product recommender projects in this portfolio.

## Real results (dedup-aware split, seed=3, fully reproducible)

| Model | Accuracy | Macro F1 | Train time | Predict time |
|---|---|---|---|---|
| Naive Bayes | 94.87% | 0.9474 | fastest (~0.2s) | ~30ms |
| Logistic Regression | 99.53% | 0.9950 | fast (~0.7s) | ~30ms |
| **Linear SVM** | **99.84%** | **0.9984** | fast (~0.3s) | ~30ms |
| MLP (small neural net) | 99.22% | 0.9918 | **slowest (~3.6s, 5-15x)** | ~30ms |

**Linear SVM wins, and it's cheap.** Naive Bayes is fastest but
genuinely less accurate — not just "a simpler baseline that's fine,"
a real ~5-point accuracy gap. **The neural net is the most expensive
to train by a wide margin, for no accuracy improvement** over the
simpler linear models — a real, honest finding worth stating plainly:
more model complexity didn't buy anything here. This is a
well-documented pattern in text classification with TF-IDF/bag-of-
words features — linear models are famously strong on this
representation, and a neural net's theoretical edge (learning
nonlinear feature interactions) mostly matters when the input
representation doesn't already make classes close to linearly
separable, which TF-IDF does here.

**Only 1 misclassification in the entire 643-ticket test set** (Linear
SVM), and it's a genuinely ambiguous case, not a model failure:

```
TRUE=general_inquiry  PRED=billing  TEXT="Can you explian how my account renewal."
```

That ticket opens with a general_inquiry pattern ("Can you explain
how...") but its subject is billing-flavored ("my account renewal") —
deliberately mixed by the data generator. A human reading it cold
could reasonably file it under either category too.

## Explainability

Linear models expose exactly which words drove each prediction:

```
account_access  : locked, log, verify, accessed, think, code
billing         : deducted, charged, billing error, need refund, billing, refund
general_inquiry : explain, offer, difference, curious, way, question
shipping_delivery: delayed, arrived, item, damaged, delivery delayed, package
technical_issue : attempt, won, broken, freezes, broken time, feature
```

These match what a human would expect for each category — a genuinely
useful property: a support team lead could sanity-check the model's
reasoning at a glance instead of trusting an opaque accuracy number.
Naive Bayes doesn't expose coefficients the same directly-interpretable
way — a real trade-off, and notably the more accurate models here
(Logistic Regression, Linear SVM) are also the more interpretable ones.

## Running it yourself

```bash
git clone <this-repo>
cd support-ticket-classifier
pip install -r requirements.txt

python data/generate_tickets.py     # writes data/tickets.csv

pytest tests/ -v                     # 7 tests, known-answer cases

python scripts/build_notebook.py     # rebuild + execute the notebook
# or open notebooks/ticket_classification_analysis.ipynb directly -
# already committed with real, executed outputs

streamlit run app/streamlit_app.py
```

## The Streamlit app

Three tabs:
1. **Classify a ticket** — paste your own text, pick a model, see the prediction and confidence/decision scores
2. **Model comparison** — accuracy/F1 across all 4 models, per-class report for the best one
3. **What drives each prediction** — the interpretable top-word view for Logistic Regression or Linear SVM

## Tests: 7/7 passing

Every test checks a real property, not just "does it run":
- The dedup-aware split's core guarantee (no duplicate family ever
  split across train/test) holds across 5 different random seeds
- The naive split's leak is confirmed structurally possible (finds a
  seed where it happens)
- A correctness check against unambiguous new text ("I was charged
  twice..." → billing; "The app keeps crashing..." → technical_issue)
- Top features for the billing class actually contain billing-relevant
  words, not arbitrary ones
- Naive Bayes correctly returns `None` from the interpretability
  helper instead of crashing (it doesn't expose linear coefficients)



## Repo layout

```
├── data/
│   ├── generate_tickets.py       # synthetic data generator (near-dup + ambiguity injection)
│   └── tickets.csv
├── src/
│   ├── text_classifier.py        # TF-IDF + 4 model training functions
│   └── evaluate.py                # metrics + the dedup-aware split
├── tests/
│   └── test_classifier.py         # 7 tests, known-answer cases
├── notebooks/
│   └── ticket_classification_analysis.ipynb   # full analysis, real executed outputs
├── scripts/
│   └── build_notebook.py          # builds + executes the notebook programmatically
├── app/
│   └── streamlit_app.py           # interactive classify / compare / explain
└── .github/workflows/tests.yml    # CI: pytest on every push
```
