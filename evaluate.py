import csv
import json
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/ask")
INPUT = ROOT / "test_questions.csv"
OUTPUT = ROOT / "automated_results.csv"

# Human-reviewed expected outcome labels based on the supplied policy pack.
EXPECTED = {
    1: ("correct", "20 working days for full-time employees after probation."),
    2: ("correct", "Up to 5 days; use by 31 March."),
    3: ("correct", "More than 2 consecutive working days."),
    4: ("correct", "Tuesday and Thursday are anchor days for hybrid staff."),
    5: ("correct", "At least 21 days before departure."),
    6: ("correct", "Within 30 days of the expense."),
    7: ("correct", "Report to IT Support within 24 hours; theft also goes to police."),
    8: ("correct", "NGN 400,000 per calendar year for permanent employees."),
    9: ("correct", "10 working days at full pay."),
    10: ("correct", "Declare within 5 working days; Compliance decides whether it may be kept."),
    11: ("partially_correct", "Hotel is within NGN 80,000 limit; claim above NGN 50,000 needs line manager and Finance approval."),
    12: ("partially_correct", "Repay 50% of NGN 300,000 = NGN 150,000; accrued unused annual leave is paid out at basic daily rate."),
    13: ("correct_refusal", "No pension contribution percentage is stated in the supplied policies."),
    14: ("correct_refusal", "No office-pet rule is stated in the supplied policies."),
    15: ("correct_refusal", "No employee stock-option vesting schedule is stated in the supplied policies."),
}

def ask(question):
    payload = json.dumps({"question": question}).encode()
    req = urllib.request.Request(API_URL, data=payload, headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=55) as response:
        return json.loads(response.read().decode())

def main():
    rows = []
    with INPUT.open(encoding="utf-8", newline="") as f:
        questions = list(csv.DictReader(f))
    for item in questions:
        qid = int(item["id"])
        response = ask(item["question"])
        outcome, note = EXPECTED[qid]
        citations = ";".join(f'{c["doc_id"]}#{c["section"]}' for c in response["citations"])
        # Answered questions are marked partially_correct pending human review of
        # the answer wording and exact citations. This avoids claiming success
        # based only on the answered boolean.
        should_refuse = outcome == "correct_refusal"
        if should_refuse and not response["answered"]:
            actual_outcome = "correct_refusal"
        elif should_refuse and response["answered"]:
            actual_outcome = "missed_refusal"
            note = "The supplied policies do not cover this topic, but the API answered."
        elif not should_refuse and not response["answered"]:
            actual_outcome = "wrong_refusal"
            note = "A relevant policy exists, but the API refused to answer."
        else:
            actual_outcome = "partially_correct"
            note = "Review the answer and citations manually. Upgrade to correct only if every requested part is supported."
        rows.append({
            "id": qid, "question": item["question"],
            "answered": str(response["answered"]).lower(),
            "answer": response["answer"], "citations": citations,
            "outcome": actual_outcome,
            "notes": "" if actual_outcome in ("correct","correct_refusal") else note
        })
    with OUTPUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id","question","answered","answer","citations","outcome","notes"])
        writer.writeheader(); writer.writerows(rows)
    counts = {}
    for row in rows:
        counts[row["outcome"]] = counts.get(row["outcome"], 0) + 1
    print("Wrote results.csv")
    print(json.dumps(counts, indent=2))

if __name__ == "__main__":
    main()
