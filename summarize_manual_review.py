import argparse, json
from src.lr5.reporting import summarize_manual_review
p=argparse.ArgumentParser()
p.add_argument("csv", nargs="?", default="reports/generated/combined/manual_review.csv")
a=p.parse_args()
result=summarize_manual_review(a.csv)
print(json.dumps(result,ensure_ascii=False,indent=2))
