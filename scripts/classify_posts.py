from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import pandas as pd
from sentence_transformers import SentenceTransformer, util


POSITIVE_PROTOTYPES = [
    "The Uber driver was texting while driving and not watching the road.",
    "My Lyft driver kept looking at a phone instead of paying attention while driving.",
    "The rideshare driver was distracted and driving unsafely.",
    "The driver was scrolling, watching videos, or using FaceTime while driving.",
    "This post is complaining that the driver had eyes off the road.",
]

NEGATIVE_PROTOTYPES = [
    "The passenger was distracted, not the driver.",
    "The driver was using navigation or GPS safely and hands-free.",
    "This post is about price, surge, cancellation, or customer support.",
    "The complaint is about route choice, lateness, or rude behavior, not distracted driving.",
    "The post mentions a phone but not unsafe driving by the driver.",
]

DRIVER_REGEX = re.compile(r"\b(driver|rideshare driver|uber driver|lyft driver|chauffeur)\b", re.I)
DISTRACTION_REGEX = re.compile(
    r"\b(distracted|texting|scrolling|scroll|phone|cell phone|facetime|video|watching|not paying attention|eyes off (the )?road|look(ing)? at (his|her|their)? phone)\b",
    re.I,
)
COMPLAINT_REGEX = re.compile(
    r"\b(unsafe|scary|terrifying|dangerous|almost crashed|near crash|complain|report|reported|one star|1 star|bad driver)\b",
    re.I,
)
PASSENGER_REGEX = re.compile(r"\b(passenger|i was distracted|my friend was distracted)\b", re.I)
GPS_REGEX = re.compile(r"\b(gps|maps|navigation|hands[- ]?free|carplay|android auto)\b", re.I)
OTHER_ISSUES_REGEX = re.compile(
    r"\b(cancelled|canceled|surge|pricing|price|refund|late|cleanliness|support|customer service|rude)\b",
    re.I,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify Reddit submissions as distracted-driving complaints."
    )
    parser.add_argument("--input", default="output/raw_posts.csv", help="Raw posts CSV input.")
    parser.add_argument(
        "--output",
        default="output/classified_posts.csv",
        help="Classified posts CSV output.",
    )
    parser.add_argument(
        "--report",
        default="output/report.md",
        help="Markdown summary report output.",
    )
    parser.add_argument(
        "--model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Sentence Transformers model name.",
    )
    return parser.parse_args()


def combine_text(row: pd.Series) -> str:
    title = str(row.get("title", "") or "")
    selftext = str(row.get("selftext", "") or "")
    return f"{title}\n\n{selftext}".strip()


def regex_feature(pattern: re.Pattern[str], text: str) -> bool:
    return bool(pattern.search(text))


def classify_row(
    text: str,
    positive_similarity: float,
    negative_similarity: float,
) -> tuple[str, float, str]:
    has_driver = regex_feature(DRIVER_REGEX, text)
    has_distraction = regex_feature(DISTRACTION_REGEX, text)
    has_complaint = regex_feature(COMPLAINT_REGEX, text)
    passenger_only = regex_feature(PASSENGER_REGEX, text) and not has_driver
    gps_context = regex_feature(GPS_REGEX, text)
    other_issues = regex_feature(OTHER_ISSUES_REGEX, text)

    score = positive_similarity - negative_similarity
    score += 0.15 if has_driver else 0.0
    score += 0.20 if has_distraction else 0.0
    score += 0.10 if has_complaint else 0.0
    score -= 0.25 if passenger_only else 0.0
    score -= 0.15 if gps_context and not has_complaint else 0.0
    score -= 0.10 if other_issues and not has_distraction else 0.0

    reasons: list[str] = []
    if has_driver:
        reasons.append("driver_term")
    if has_distraction:
        reasons.append("distraction_term")
    if has_complaint:
        reasons.append("complaint_term")
    if passenger_only:
        reasons.append("passenger_context")
    if gps_context:
        reasons.append("gps_context")
    if other_issues:
        reasons.append("other_issue_term")

    if passenger_only:
        label = "negative"
    elif score >= 0.22 and has_driver and has_distraction:
        label = "positive"
    elif score >= 0.08 and (has_driver or has_distraction):
        label = "maybe"
    else:
        label = "negative"

    confidence = max(0.0, min(1.0, 0.5 + score))
    return label, confidence, ",".join(reasons) if reasons else "embedding_only"


def build_report(df: pd.DataFrame) -> str:
    total = len(df)
    positive_df = df[df["label"] == "positive"].copy()
    maybe_df = df[df["label"] == "maybe"].copy()

    lines: list[str] = [
        "# Reddit Distracted Driving Report",
        "",
        f"- Total retrieved submissions: {total}",
        f"- Positive distracted-driving complaints: {len(positive_df)}",
        f"- Ambiguous / maybe: {len(maybe_df)}",
        "",
        "## Counts By Brand",
        "",
    ]

    for brand in sorted(df["brand"].dropna().unique()):
        brand_df = df[df["brand"] == brand]
        brand_positive = brand_df[brand_df["label"] == "positive"]
        brand_maybe = brand_df[brand_df["label"] == "maybe"]
        lines.append(
            f"- {brand}: {len(brand_positive)} positive, {len(brand_maybe)} maybe, {len(brand_df)} total"
        )

    lines.extend(["", "## Positive Counts By Month", ""])

    if positive_df.empty:
        lines.append("- No positive submissions found.")
    else:
        positive_df["month"] = pd.to_datetime(positive_df["created_iso"]).dt.strftime("%Y-%m")
        monthly = (
            positive_df.groupby(["brand", "month"])
            .size()
            .reset_index(name="count")
            .sort_values(["brand", "month"])
        )
        for _, row in monthly.iterrows():
            lines.append(f"- {row['brand']} {row['month']}: {int(row['count'])}")

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- These counts are approximate and depend on Reddit search recall, query wording, and the classifier thresholds.",
            "- Review `maybe` rows and a sample of `positive` rows before using the totals externally.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    report_path = Path(args.report)

    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    df = pd.read_csv(input_path)
    if df.empty:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        report_path.write_text("# Reddit Distracted Driving Report\n\n- No submissions found.\n", encoding="utf-8")
        return 0

    df["text"] = df.apply(combine_text, axis=1)

    model = SentenceTransformer(args.model)
    text_embeddings = model.encode(df["text"].tolist(), convert_to_tensor=True, normalize_embeddings=True)
    positive_embeddings = model.encode(
        POSITIVE_PROTOTYPES, convert_to_tensor=True, normalize_embeddings=True
    )
    negative_embeddings = model.encode(
        NEGATIVE_PROTOTYPES, convert_to_tensor=True, normalize_embeddings=True
    )

    positive_scores = util.cos_sim(text_embeddings, positive_embeddings).max(dim=1).values.cpu().tolist()
    negative_scores = util.cos_sim(text_embeddings, negative_embeddings).max(dim=1).values.cpu().tolist()

    labels: list[str] = []
    confidences: list[float] = []
    reasons: list[str] = []

    for text, positive_score, negative_score in zip(
        df["text"].tolist(), positive_scores, negative_scores, strict=True
    ):
        label, confidence, reason = classify_row(text, positive_score, negative_score)
        labels.append(label)
        confidences.append(round(confidence, 4))
        reasons.append(reason)

    df["positive_similarity"] = positive_scores
    df["negative_similarity"] = negative_scores
    df["label"] = labels
    df["confidence"] = confidences
    df["reasons"] = reasons

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)
    report_path.write_text(build_report(df), encoding="utf-8")

    positive_count = int((df["label"] == "positive").sum())
    maybe_count = int((df["label"] == "maybe").sum())
    print(
        f"Wrote {len(df)} classified submissions to {output_path}. "
        f"positive={positive_count} maybe={maybe_count}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
