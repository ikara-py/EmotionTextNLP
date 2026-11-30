from datasets import load_dataset
from pathlib import Path
def line(num):
    print('=' * num)
    
def print_title(text='not provided'):
    line(50)
    print(text)
    line(50)

''' Define the emotion mapping '''

EMOTION_MAPPING = {0: "sadness", 
                   1: "joy", 
                   2: "love", 
                   3: "anger", 
                   4: "fear", 
                   5: "surprise"}

PROCESSED_DIR = Path('../data/processed/')

def load_datasets():
    dataset = load_dataset("dair-ai/emotion")
    train_df = dataset["train"].to_pandas()
    val_df = dataset["validation"].to_pandas()
    test_df = dataset["test"].to_pandas()
    dataframes = [ ('train',train_df), ('val', val_df), ('test', test_df) ]

    return train_df, val_df, test_df, dataframes