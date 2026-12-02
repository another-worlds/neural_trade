"""How often did the first independent check of a change find a defect? (page 6, section 4.10)

Reads docs/BACKLOG.md. An item counts as checked when its text records a QA verdict (QA, qa-deep: PASS or FAIL). It
counts as "first check found a defect" when the text records a FAIL, a repair round or a QA history with a FAIL.
Prints the counts and the item ids, and writes data/qa_fail_rate.json.

This is a proxy, not a defect census: a FAIL can be a wrong number, a broken test or a missing criterion, and items
verified by the lead alone (D-060) are not counted.

    C:/Users/Step/miniforge3/envs/nt/python docs/presentation/architecture_paths/scripts/qa_fail_rate.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
text = (REPO / "docs" / "BACKLOG.md").read_text(encoding="utf-8")

# Items are level-3 headings "### NT-123 ..." (the table at the top only lists them).
parts = re.split(r"(?m)^### (NT-\d+)\b", text)
items = {parts[i]: parts[i + 1] for i in range(1, len(parts) - 1, 2)}

verdict = re.compile(r"\b(?:QA|qa-deep|qa)\b[^\n]{0,120}?\b(PASS|FAIL)\b")
# Upper-case FAIL is the QA verdict word ("tests fail on the base commit" is not); a repair round of this item, not of
# another one ("NT-037's repair round 1", "folded into NT-104 repair 1").
failed = re.compile(r"\bFAIL\b|(?<!NT-\d{3}'s )(?<!into NT-\d{3} )\brepair (?:round )?[12]\b|QA history|after (?:two )?repair round")
# Read by hand: NT-187's FAIL is the case design QA predicted for NT-051 ("would record a FAIL"), not a defect found;
# NT-183's "repair 2" is NT-030's repair round, quoted in NT-183's context.
NOT_A_DEFECT = {"NT-187", "NT-183"}
checked, found = [], []
for nt, body in items.items():
    if not verdict.search(body):
        continue
    checked.append(nt)
    if failed.search(body) and nt not in NOT_A_DEFECT:
        found.append(nt)

out = {"items_with_qa_verdict": len(checked), "first_check_found_defect": len(found),
       "share": round(len(found) / len(checked), 3) if checked else None,
       "found_ids": found, "source": "docs/BACKLOG.md, scripts/qa_fail_rate.py"}
(HERE.parent / "data" / "qa_fail_rate.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"items with a QA verdict: {len(checked)}; the first check found a defect: {len(found)} ({out['share']:.0%})")
print("found:", " ".join(found))
