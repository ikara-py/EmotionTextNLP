import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud

def plot_class_balance(df):

    df['emotion'].value_counts().sort_index().plot(kind='bar')

    plt.title('Emotion Class Distribution')
    plt.xlabel('Emotion')
    plt.ylabel('Number of Samples')
    plt.tight_layout()
    plt.show()



def plot_text_length(df):

    text_length = df['cleaned'].str.split().str.len()

    text_length.hist(bins=30)

    plt.title('Text Length Distribution')
    plt.xlabel('Number of Words')
    plt.ylabel('Number of Messages')
    plt.tight_layout()
    plt.show()


def target_emotion(df, emotion):
    text = " ".join(df[df['emotion'] == emotion]['cleaned'])
    wordcloud = WordCloud(width=800, 
                            height=400, 
                            background_color='white' ).generate(text)

    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.title(f'WordCloud - {emotion}')
    plt.axis('off')
    plt.show()

def plot_wordclouds(df):

    for emotion in df['emotion'].unique():
        target_emotion(df, emotion)


def top_words(df, emotion, n=10):

    words = ' '.join(
        df[df['emotion'] == emotion]['cleaned']
    ).split()

    return pd.Series(words).value_counts().head(n)