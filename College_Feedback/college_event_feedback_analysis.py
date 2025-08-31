
"""
College Event Feedback Analysis – Task 3
End-to-end pipeline (no internet required)
- Loads dataset
- Cleans data
- EDA & KPIs
- Simple lexicon sentiment
- Charts with matplotlib (no seaborn)
- Exports summary tables
"""

import pandas as pd
import numpy as np
import re
import os
import matplotlib.pyplot as plt
from collections import Counter

DATA_PATH = "college_event_feedback_task3.csv"  # put the CSV in the same folder or provide full path

# ---------- Helpers ----------
POS_WORDS = set([
    "great","engaging","loved","informative","well","interactive","fun","helpful","smooth","amazing",
    "good","excellent","clear","insightful","valuable","awesome","super"
])
NEG_WORDS = set([
    "poor","boring","long","unclear","bad","disorganized","confusing","low","worse","worst","late",
    "noisy","issue","problem","hard"
])

def simple_sentiment(text):
    if not isinstance(text, str) or not text.strip():
        return 0.0
    tokens = re.findall(r"[a-z']+", text.lower())
    if not tokens:
        return 0.0
    pos = sum(1 for t in tokens if t in POS_WORDS)
    neg = sum(1 for t in tokens if t in NEG_WORDS)
    score = (pos - neg) / max(1, (pos + neg))
    return score

def label_from_score(s):
    if s > 0.2: return "Positive"
    if s < -0.2: return "Negative"
    return "Neutral"

# ---------- Load ----------
df = pd.read_csv(DATA_PATH)

# ---------- Clean ----------
# Drop obvious duplicates
df = df.drop_duplicates()

# Coerce ratings to numeric in case of stray strings
for col in ["Speaker_Rating","Content_Rating","Logistics_Rating","Overall_Rating","Age"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Handle missing (synthetic dataset should have none, but for robustness)
df["Overall_Rating"] = df["Overall_Rating"].fillna(df[["Speaker_Rating","Content_Rating","Logistics_Rating"]].mean(axis=1).round())
df["Would_Recommend"] = df["Would_Recommend"].fillna("No")

# ---------- KPIs ----------
kpis = {
    "Total_Responses": int(len(df)),
    "Avg_Overall_Rating": round(df["Overall_Rating"].mean(), 2),
    "Recommend_Rate_%": round(100 * (df["Would_Recommend"].str.lower()=="yes").mean(), 2)
}
kpi_df = pd.DataFrame([kpis])
kpi_df.to_csv("kpis.csv", index=False)

# ---------- Sentiment ----------
df["Comment_Sentiment"] = df["Comments"].apply(simple_sentiment)
df["Sentiment_Label"] = df["Comment_Sentiment"].apply(label_from_score)

# ---------- Aggregations ----------
by_dept = df.groupby("Department").agg(
    Responses=("Student_ID","count"),
    Avg_Rating=("Overall_Rating","mean"),
    Recommend_Rate=("Would_Recommend", lambda s: (s.str.lower()=="yes").mean())
).reset_index()
by_dept["Avg_Rating"] = by_dept["Avg_Rating"].round(2)
by_dept["Recommend_Rate_%"] = (by_dept["Recommend_Rate"]*100).round(2)
by_dept = by_dept.drop(columns=["Recommend_Rate"])
by_dept.to_csv("by_department.csv", index=False)

by_event = df.groupby(["Event_Name","Session_Type"]).agg(
    Responses=("Student_ID","count"),
    Avg_Rating=("Overall_Rating","mean"),
    Positive_Comments=("Sentiment_Label", lambda s: (s=="Positive").mean())
).reset_index()
by_event["Avg_Rating"] = by_event["Avg_Rating"].round(2)
by_event["Positive_Comments_%"] = (by_event["Positive_Comments"]*100).round(2)
by_event = by_event.drop(columns=["Positive_Comments"])
by_event.to_csv("by_event.csv", index=False)

# ---------- Word Frequency (quick insights) ----------
def bag_of_words(series, min_len=4):
    tokens = []
    for txt in series.dropna().astype(str):
        tokens += re.findall(r"[a-z']+", txt.lower())
    tokens = [t for t in tokens if len(t) >= min_len]
    return Counter(tokens)

top_comment_words = bag_of_words(df["Comments"]).most_common(30)
pd.DataFrame(top_comment_words, columns=["word","count"]).to_csv("top_comment_words.csv", index=False)

# ---------- Charts (matplotlib only, no explicit colors) ----------
os.makedirs("charts", exist_ok=True)

# 1) Distribution of Overall Rating
plt.figure()
df["Overall_Rating"].value_counts().sort_index().plot(kind="bar")
plt.title("Overall Rating Distribution")
plt.xlabel("Rating")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("charts/overall_rating_distribution.png")
plt.close()

# 2) Recommend Rate by Department (top 10 by responses)
dept_sorted = by_dept.sort_values("Responses", ascending=False).head(10)
plt.figure()
plt.bar(dept_sorted["Department"], dept_sorted["Recommend_Rate_%"])
plt.title("Recommend Rate by Department (Top 10)")
plt.xlabel("Department")
plt.ylabel("Recommend Rate (%)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("charts/recommend_rate_by_department.png")
plt.close()

# 3) Avg Rating by Session Type
avg_by_session = df.groupby("Session_Type")["Overall_Rating"].mean().round(2).sort_values(ascending=False)
plt.figure()
avg_by_session.plot(kind="bar")
plt.title("Average Rating by Session Type")
plt.xlabel("Session Type")
plt.ylabel("Average Rating")
plt.tight_layout()
plt.savefig("charts/avg_rating_by_session_type.png")
plt.close()

# 4) Sentiment Label Share
sent_share = df["Sentiment_Label"].value_counts(normalize=True).sort_index()
plt.figure()
sent_share.plot(kind="pie", autopct="%1.0f%%")
plt.title("Comment Sentiment Share")
plt.ylabel("")
plt.tight_layout()
plt.savefig("charts/sentiment_share.png")
plt.close()

# 5) Top Events by Positive Comments % (Top 8)
top_pos = by_event.sort_values("Positive_Comments_%", ascending=False).head(8)
plt.figure()
plt.barh(top_pos["Event_Name"], top_pos["Positive_Comments_%"])
plt.title("Top Events by Positive Comments %")
plt.xlabel("Positive Comments (%)")
plt.ylabel("Event")
plt.tight_layout()
plt.savefig("charts/top_events_positive.png")
plt.close()

print("Analysis complete. Files written:",
      "kpis.csv, by_department.csv, by_event.csv, top_comment_words.csv, charts/*.png")
