# Evaluating Small Language Models for News Summarization

This repository contains code used to evaluate small language models (SLMs) on the **NewsSumm** Indian-English news summarization dataset.

## 🚀 Dataset
We use:
- **NewsSumm** (`midas/NewsSumm`)
- Contains Indian-English news articles + human-written summaries.

## 🧠 Models Evaluated
- Gemma-2B
- LLaMA-3.2-3B
- Mistral-NeMo-3B

## 📁 Repository Structure
```
src/
    download_newssumm.py
    preprocess.py
    summarize.py
    evaluate.py
    utils.py
results/
main.py
requirements.txt
README.md
```

## ▶️ How to Run
```bash
pip install -r requirements.txt
python main.py
```

## 📈 Results
ROUGE scores, length-sensitivity analysis, and example summaries are stored in `/results`.

## 📄 Paper
This code supports the analysis in the project:
"Evaluating Small Language Models for News Summarization: Implications and Factors Influencing Performance."
