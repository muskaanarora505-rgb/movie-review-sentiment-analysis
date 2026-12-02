# Tableau Dashboard — Build Guide

Use **Tableau Public** (free, runs on Mac and Windows). All files come from `tableau/`, which
`movie_sentiment.ipynb` produces.

| File | Grain | Used for |
|---|---|---|
| `reviews_summary.csv` | 1 row per review (49,582) | Sentiment distribution, length patterns |
| `predictions.csv` | 1 row per test review (9,917) | Model performance, errors, confidence |
| `top_terms.csv` | 40 terms | Word-level insights (model weights) |
| `sql_phrase_analysis.csv` | 12 phrases | Phrase → % positive (from the SQL section) |
| `model_comparison.csv` | 6 models | Model comparison |
| `threshold_tradeoff.csv` | 5 thresholds | Business trade-off |

Connect: **Text file** → add each CSV as a separate data source (no joins needed).

## Calculated fields (in `predictions`)

```
Accuracy            = AVG([Correct])
Error Rate          = 1 - AVG([Correct])
Is Error            = IF [Correct] = 0 THEN "Error" ELSE "Correct" END
Avg Confidence      = AVG([Confidence])
False Positives     = SUM(IF [Error Type] = "False positive" THEN 1 ELSE 0 END)
False Negatives     = SUM(IF [Error Type] = "False negative" THEN 1 ELSE 0 END)
```

In `top_terms`: `Abs Weight = ABS([Weight])`.

## Sheets

1. **KPI band** (`predictions`): Accuracy, Error Rate, Avg Confidence, and the ROC-AUC from
   `model_comparison` as text. Use BANs (big numbers).
2. **Sentiment distribution** (`reviews_summary`): bar of COUNT by Sentiment.
3. **Length pattern** (`reviews_summary`): Length Bucket on Columns, CNT on Rows, Sentiment on Colour,
   % of total computed along the bucket. Insight: length barely changes sentiment.
4. **Top words** (`top_terms`): diverging bar. Term on Rows (sorted by Weight), Weight on Columns,
   Direction on Colour (green/red). Highlight `Is Negated Term` with a border or shape.
5. **Phrase sentiment** (`sql_phrase_analysis`): Phrase on Rows, Pct Positive on Columns, reference line at 50%.
   Shows "not bad" is mostly positive, which is why negation handling matters.
6. **Confusion matrix** (`predictions`): Sentiment (actual) on Rows, Predicted on Columns, CNT as text,
   square marks coloured by count.
7. **Accuracy by confidence** (`predictions`): Confidence Band on Columns, Accuracy as bars and CNT as a
   line (dual axis). Insight: low-confidence reviews are where the errors are.
8. **Accuracy by length** (`predictions`): Length Bucket vs Accuracy.
9. **Error explorer** (`predictions`): table filtered to Is Error = Error; columns: Sentiment, Predicted,
   Confidence, Review Snippet. Sort by Confidence descending → the most confident mistakes.
10. **Model comparison** (`model_comparison`): bar of CV F1 (mean) by Model, with Test ROC-AUC as a label.
11. **Threshold trade-off** (`threshold_tradeoff`): line of Negative Recall and Negative Precision by Threshold.

## Dashboards
- **Dashboard 1 – Audience sentiment:** KPI band, 2, 3, 4, 5
- **Dashboard 2 – Model performance:** KPI band, 6, 7, 8, 10, 11
- **Dashboard 3 – Error explorer:** 9, with filter actions from sheets 6 and 7 (click the FP cell → the table
  shows those reviews)

Add filters (Length Bucket, Confidence Band, Error Type) and apply them to all sheets that use `predictions`.

## Publish
File → Save to Tableau Public → copy the URL → add it to the README and the resume.

## Interview talking points
- "The dashboard is used for error analysis: clicking a confusion-matrix cell shows the actual
  misclassified reviews, which is how I found the sarcasm and plot-summary failure patterns."
- "Accuracy by confidence band shows where to place a human-review or LLM fallback threshold."
