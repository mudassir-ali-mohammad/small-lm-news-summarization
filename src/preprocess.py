import re
from datasets import DatasetDict
from sklearn.model_selection import train_test_split

def clean_text(text):
    text = re.sub(r"\s+", " ", text).strip()
    return text

def preprocess_dataset(dataset):
    dataset = dataset.map(lambda x: {
        "article": clean_text(x["article"]),
        "summary": clean_text(x["summary"])
    })
    return dataset

def train_val_split(dataset, test_size=0.1):
    train, val = train_test_split(dataset, test_size=test_size, random_state=42)
    return DatasetDict({
        "train": train,
        "validation": val
    })
