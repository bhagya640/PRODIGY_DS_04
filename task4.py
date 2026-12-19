import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
from collections import Counter
from wordcloud import WordCloud
from pathlib import Path

# Get project paths
project_folder = Path(__file__).resolve().parent.parent
output_folder = Path(__file__).resolve().parent

# Load dataset
df = pd.read_csv(
    project_folder / "twitter_training.csv",
    header=None,
    names=["ID", "Entity", "Sentiment", "Tweet"]
)

# Display first five rows
print("First five rows:")
print(df.head())

# Check dataset information
print("\nDataset Information:")
df.info()

# Check sentiment distribution
print("\nSentiment Distribution:")
print(df["Sentiment"].value_counts())

# Visualize sentiment distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Sentiment")
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Tweets")
plt.tight_layout()
plt.savefig(output_folder / "sentiment_distribution.png")
plt.show()

# Clean tweet text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# Remove missing tweets
df = df.dropna(subset=["Tweet"]).copy()

# Apply text cleaning
df["Clean_Tweet"] = df["Tweet"].apply(clean_text)

print("\nCleaned Tweets:")
print(df[["Tweet", "Clean_Tweet"]].head())

# Word frequency analysis
all_words = " ".join(
    df["Clean_Tweet"].dropna().astype(str)
)

word_counts = Counter(all_words.split())

print("\nMost Common Words:")
print(word_counts.most_common(20))

# Generate WordCloud
if all_words.strip():
    wordcloud = WordCloud(
        width=1000,
        height=500,
        background_color="white",
        max_words=100
    ).generate(all_words)

    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.axis("off")
    plt.title("Most Common Words in Tweets")
    plt.tight_layout()
    plt.savefig(output_folder / "wordcloud.png")
    plt.show()

print("\nTask 04 Sentiment Analysis Completed Successfully!")