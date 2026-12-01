
from src.emotiontext import config
import re


def remove_empty_text(df):

    empty_mask = df["text"].str.strip().eq("")

    df = df[~empty_mask].copy()

    empty_count = empty_mask.sum()

    return df, empty_count


def remove_invalid_labels(df):

    invalid_mask = ~df["label"].isin(config.EMOTION_MAPPING.keys())

    invalid_count = invalid_mask.sum()

    df = df[~invalid_mask].copy()

    return df, invalid_count


def remove_conflicting_labels(df):

    conflicting_mask = df.groupby("text")["label"].transform("nunique") > 1

    conflicting_count = conflicting_mask.sum()

    df = df[~conflicting_mask].copy()

    return df, conflicting_count


def remove_duplicates(df):
    duplicate_mask = df.duplicated(subset=["text"], keep="first")
    duplicate_count = duplicate_mask.sum()
    df = df[~duplicate_mask].copy()
    return df, duplicate_count


def map_emotion_values(df):
    df["emotion"] = df["label"].map(config.EMOTION_MAPPING)
    return df


def clean_text(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^\w\s]|\_|\d", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_text_column(df):
    df = df.copy()
    df["cleaned"] = df["text"].apply(clean_text)
    return df


def clean_dataset(df):
    initial_count = len(df)

    # Count missing values across all columns.
    missing_count = df.isnull().sum().sum()

    # Remove rows with missing text or labels.
    df = df.dropna(subset=["text", "label"]).copy()

    # Remove empty text.
    df, empty_count = remove_empty_text(df)

    # Remove invalid labels.
    df, invalid_count = remove_invalid_labels(df)

    # Remove conflicting labels within this individual split.
    df, conflicting_count = remove_conflicting_labels(df)

    # Remove duplicate messages within this individual split.
    df, duplicate_count = remove_duplicates(df)

    # Map numeric labels to emotion names.
    df = map_emotion_values(df)

    removed_count = initial_count - len(df)

    report = {
        "Initial samples": initial_count,
        "Missing values": missing_count,
        "Empty texts": empty_count,
        "Invalid labels": invalid_count,
        "Conflicting messages removed": conflicting_count,
        "Duplicate messages removed": duplicate_count,
        "Total removed": removed_count,
        "Final samples": len(df)
    }

    return df.reset_index(drop=True), report