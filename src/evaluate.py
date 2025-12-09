from rouge_score import rouge_scorer

def rouge_scores(preds, refs):
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    results = [scorer.score(r, p) for p, r in zip(preds, refs)]
    return results

def length_sensitivity(article, model, tokenizer):
    """
    Evaluates how summary quality changes as the model sees truncated inputs.
    """
    lengths = [100, 200, 300]
    outputs = {}

    for l in lengths:
        truncated = article[:l]
        summary = generate_summary(model, tokenizer, truncated)
        outputs[l] = summary

    return outputs
