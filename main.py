from src.download_newssumm import load_newssumm
from src.preprocess import preprocess_dataset, train_val_split
from src.summarize import load_model, generate_summary
from src.evaluate import rouge_scores
from src.utils import log

def main():
    log("Loading NewsSumm dataset...")
    ds = load_newssumm()

    log("Preprocessing...")
    ds = preprocess_dataset(ds)

    log("Splitting...")
    splits = train_val_split(ds)

    log("Loading model...")
    tokenizer, model = load_model("google/gemma-2b")

    log("Running summaries...")
    preds = []
    refs = []

    for row in splits["validation"][:20]:
        pred = generate_summary(model, tokenizer, row["article"])
        preds.append(pred)
        refs.append(row["summary"])

    log("Evaluating...")
    scores = rouge_scores(preds, refs)
    print(scores)

if __name__ == "__main__":
    main()
