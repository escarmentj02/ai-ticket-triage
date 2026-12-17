import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path


def tokens(text):
    return re.findall(r"[a-z]{2,}", text.lower())


class TicketTriageModel:
    def fit(self, rows):
        rows = list(rows)
        if not rows:
            raise ValueError("at least one labeled ticket is required")
        self.labels = Counter(row["label"] for row in rows)
        self.words = defaultdict(Counter)
        self.totals = Counter()
        self.vocabulary = set()
        for row in rows:
            label = row["label"]
            terms = tokens(row["text"])
            self.words[label].update(terms)
            self.totals[label] += len(terms)
            self.vocabulary.update(terms)
        if not self.vocabulary:
            raise ValueError("training tickets must contain at least one word")
        return self

    def predict(self, text):
        if not isinstance(text, str):
            raise ValueError("ticket text must be a string")
        terms = tokens(text)
        if not terms:
            raise ValueError("ticket text must include at least one word")
        total_rows = sum(self.labels.values())
        scores = {}
        evidence = {}
        for label, count in self.labels.items():
            score = math.log(count / total_rows)
            contributions = []
            denominator = self.totals[label] + len(self.vocabulary)
            for term in terms:
                contribution = math.log((self.words[label][term] + 1) / denominator)
                score += contribution
                if self.words[label][term]:
                    contributions.append((term, round(contribution, 3)))
            scores[label] = score
            evidence[label] = sorted(contributions, key=lambda item: item[1], reverse=True)[:3]
        winner = max(scores, key=scores.get)
        return {"queue": winner, "confidence": round(self._confidence(scores, winner), 3), "evidence": evidence[winner]}

    @staticmethod
    def _confidence(scores, winner):
        highest = scores[winner]
        denominator = sum(math.exp(value - highest) for value in scores.values())
        return 1 / denominator


def load_model():
    rows = json.loads((Path(__file__).parent / "examples" / "tickets.json").read_text(encoding="utf-8"))
    return TicketTriageModel().fit(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    args = parser.parse_args()
    try:
        result = load_model().predict(args.text)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
