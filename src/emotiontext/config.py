from datasets import load_dataset
from pathlib import Path
import pandas as pd


def line(num):
    print('=' * num)


def print_title(text='not provided'):
    line(50)
    print(text)
    line(50)


# Define the emotion mapping
EMOTION_MAPPING = {0: "sadness", 
                   1: "joy", 
                   2: "love", 
                   3: "anger", 
                   4: "fear", 
                   5: "surprise" }


PROCESSED_DIR = Path('../data/processed/')
RAW_DIR = Path('../data/raw/')
files_names = ['train.csv', 'val.csv', 'test.csv']


def load_datasets():

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if all((RAW_DIR / file).exists() for file in files_names):

        train_df = pd.read_csv(RAW_DIR / 'train.csv')
        val_df = pd.read_csv(RAW_DIR / 'val.csv')
        test_df = pd.read_csv(RAW_DIR / 'test.csv')

    else:

        dataset = load_dataset("dair-ai/emotion")

        train_df = dataset["train"].to_pandas()
        val_df = dataset["validation"].to_pandas()
        test_df = dataset["test"].to_pandas()

        train_df.to_csv(RAW_DIR / 'train.csv', index=False)
        val_df.to_csv(RAW_DIR / 'val.csv', index=False)
        test_df.to_csv(RAW_DIR / 'test.csv', index=False)

    dataframes = [('train', train_df),
                  ('val', val_df),
                  ('test', test_df) ]

    return train_df, val_df, test_df, dataframes


def load_clean_datasets():

    if all((PROCESSED_DIR / file).exists() for file in files_names):

        train_df = pd.read_csv(PROCESSED_DIR / 'train.csv')
        val_df = pd.read_csv(PROCESSED_DIR / 'val.csv')
        test_df = pd.read_csv(PROCESSED_DIR / 'test.csv')

    else:
        raise FileNotFoundError("Cleaned datasets not found in PROCESSED_DIR")

    return train_df, val_df, test_df