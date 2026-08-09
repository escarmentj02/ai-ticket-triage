# AI Ticket Triage

A transparent, local-first support-ticket classifier. It predicts a routing queue from labeled examples and returns the terms that influenced its decision.

## Run

```powershell
python triage.py --text "My card payment was declined twice"
python -m unittest discover -s tests
```

## Approach

This project deliberately uses a small multinomial Naive Bayes implementation instead of a hosted model. That keeps the example reproducible, makes the scoring inspectable, and provides a clear baseline for later model evaluation.

## Evaluation

`examples/tickets.json` is split deterministically in code for a quick smoke test. Extend it with production-like labels before making routing decisions from the model.
