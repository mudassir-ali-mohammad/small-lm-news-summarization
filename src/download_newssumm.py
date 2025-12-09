from datasets import load_dataset

def load_newssumm(split="train"):
    """
    Loads the NewsSumm Indian-English summarization dataset.
    """
    dataset = load_dataset("midas/NewsSumm", split=split)
    return dataset

if __name__ == "__main__":
    ds = load_newssumm()
    print(ds[0])
