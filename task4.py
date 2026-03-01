import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud
import re

# Load dataset
df = pd.read_csv("social_data.csv")  # Replace with your filename
print(df.head())

# Clean text
def clean_text(txt):
    txt = re.sub(r'http\S+|www.\S+', '', txt)
    txt = re.sub(r'@[\w]+', '', txt)
    txt = re.sub(r'[^A-Za-z\s]', '', txt)
    return txt.lower()

df['clean_text'] = df['text'].apply(clean_text)

# Sentiment Analysis
analyzer = SentimentIntensityAnalyzer()

def get_sentiment(text):
    score = analyzer.polarity_scores(text)["compound"]
    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    else:
        return "Neutral"

df["sentiment"] = df["clean_text"].apply(get_sentiment)

# Visualize sentiment distribution
plt.figure(figsize=(8,5))
sns.countplot(x="sentiment", data=df, palette="coolwarm")
plt.title("Sentiment Distribution")
plt.show()

# Word clouds
pos_words = " ".join(df[df["sentiment"]=="Positive"]["clean_text"])
neg_words = " ".join(df[df["sentiment"]=="Negative"]["clean_text"])

wordcloud_pos = WordCloud(width=600, height=400).generate(pos_words)
wordcloud_neg = WordCloud(width=600, height=400).generate(neg_words)

plt.figure(figsize=(14,6))
plt.subplot(1,2,1)
plt.imshow(wordcloud_pos, interpolation="bilinear")
plt.title("Positive Words")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(wordcloud_neg, interpolation="bilinear")
plt.title("Negative Words")
plt.axis("off")
plt.show()