from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

def load_model(model_name="google/gemma-2b"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model

def generate_summary(model, tokenizer, text, max_len=128):
    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    summary_ids = model.generate(
        inputs["input_ids"],
        max_new_tokens=max_len,
        num_beams=4
    )
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)
