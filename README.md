# Sarcasm Detection in Romanized Hindi (Hinglish)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E)](https://huggingface.co/docs/transformers)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Binary sarcasm detection (YES / NO) on short social-media texts written in Romanized Hindi, Hindi-English code-mixed text, and English. The notebooks compare two approaches on the same train/test split:

1. **Fine-tuned encoders.** Seven pretrained transformer encoders (BERT, DeBERTa-v3, ELECTRA, XLM-R, XLNet, ALBERT, FinBERT) fine-tuned as sequence classifiers, some with LoRA, EDA text augmentation and class-weighted loss.
2. **Zero-shot LLM prompting.** Five decoder LLMs (Llama 3.1 8B, Llama 3.2 1B, Gemma 2B, Mistral Small 24B, Phi-4) loaded in 4-bit and asked to answer YES or NO for each text.

These are exploratory experiment notebooks rather than a packaged pipeline.

## Dataset

`train.csv` and `test.csv`, columns `ID`, `Tweet`, `Label` (`YES` = sarcastic, `NO` = not sarcastic).

| Split | Texts | YES | NO |
|---|---:|---:|---:|
| Train | 9,840 | 6,495 | 3,345 |
| Test | 2,109 | 1,403 | 706 |

## Notebooks

The notebook file names are short working names. This table maps each one to what it does.

| Notebook | Model | Approach |
|---|---|---|
| `r.ipynb` | `microsoft/deberta-v3-base` | Full fine-tuning, 10 epochs |
| `rr.ipynb` | `bert-base-uncased` | Data inspection (shapes, missing values), then two runs: LoRA (r = 128) + EDA augmentation + class-weighted, label-smoothed loss for 15 epochs; and plain full fine-tuning for 10 epochs |
| `x.ipynb` | `google/electra-base-discriminator` | LoRA (r = 128) + EDA augmentation + class-weighted, label-smoothed loss, 15 epochs |
| `rrx.ipynb` | `xlm-roberta-base` | Full fine-tuning, 10 epochs |
| `rx.ipynb` | `xlnet-base-cased` | Full fine-tuning, 10 epochs |
| `xx.ipynb` | `albert-base-v2` | Full fine-tuning, 10 epochs |
| `mistral.ipynb` | `ProsusAI/finbert`; `mistralai/Mistral-Small-24B-Instruct-2501` | Cell 1: FinBERT full fine-tuning, 10 epochs. Cell 2: zero-shot prompting of Mistral Small 24B |
| `llama.ipynb` | `meta-llama/Llama-3.1-8B` | Zero-shot prompting, 4-bit |
| `llama3-2.ipynb` | `meta-llama/Llama-3.2-1B` | Zero-shot prompting, 4-bit |
| `gemma.ipynb` | `google/gemma-2b` | Cell 1: fine-tuning attempt (ran out of GPU memory). Cell 2: zero-shot prompting, 4-bit |
| `phi4.ipynb` | `microsoft/phi-4` | Three zero-shot prompting attempts with different prompts and answer parsing |

## Results

Test-set numbers from the classification reports printed in the notebooks (2,109 texts unless noted).

**Fine-tuned encoders**

| Model | Notebook | Accuracy | Macro-F1 |
|---|---|---:|---:|
| DeBERTa-v3-base | `r.ipynb` | **0.987** | **0.99** |
| BERT-base (full fine-tuning) | `rr.ipynb` | **0.987** | **0.99** |
| BERT-base (LoRA + EDA) | `rr.ipynb` | 0.986 | 0.98 |
| FinBERT | `mistral.ipynb` | 0.986 | 0.98 |
| XLM-RoBERTa-base | `rrx.ipynb` | 0.984 | 0.98 |
| XLNet-base | `rx.ipynb` | 0.984 | 0.98 |
| ELECTRA-base (LoRA + EDA) | `x.ipynb` | 0.983 | 0.98 |
| ALBERT-base-v2 | `xx.ipynb` | 0.983 | 0.98 |

**Zero-shot LLMs**

| Model | Notebook | Accuracy | Macro-F1 | Note |
|---|---|---:|---:|---|
| Llama 3.1 8B | `llama.ipynb` | 0.604 | 0.59 | |
| Gemma 2B | `gemma.ipynb` | 0.599 | 0.45 | First 1,039 test texts only |
| Mistral Small 24B | `mistral.ipynb` | 0.546 | 0.54 | |
| Llama 3.2 1B | `llama3-2.ipynb` | 0.403 | 0.35 | Many unparseable answers |
| Phi-4 | `phi4.ipynb` | 0.665 | 0.40 | Best of three attempts; predicts YES for everything |

Fine-tuned encoders all land at about 98 to 99% accuracy, while zero-shot LLMs stay close to the majority-class baseline (66.5% YES). Answers that contain neither YES nor NO are counted as wrong for the LLMs, which hurts the small models most.

Two caveats. The Hugging Face `Trainer` runs use the test set as the evaluation set during training, so checkpoint selection saw the test data. And 20 texts appear in both `train.csv` and `test.csv`.

## Repository structure

```
.
├── train.csv, test.csv      # Labeled data
├── r.ipynb, rr.ipynb, rrx.ipynb, rx.ipynb, x.ipynb, xx.ipynb
│                            # Encoder fine-tuning runs (see the table above)
├── mistral.ipynb            # FinBERT fine-tuning + Mistral Small zero-shot
├── llama.ipynb, llama3-2.ipynb, gemma.ipynb, phi4.ipynb
│                            # Zero-shot LLM prompting
└── requirements.txt
```

## Getting started

```bash
git clone https://github.com/pramanik-souvik/romanized-hindi-sarcasm.git
cd romanized-hindi-sarcasm
pip install -r requirements.txt
```

Run notebooks from the repository root so they find `train.csv` and `test.csv`. `rr.ipynb`'s first cell reads from `data/` instead; adjust the path if needed. The LLM notebooks need a CUDA GPU with `bitsandbytes`, and the Llama and Gemma checkpoints require accepting their licenses on Hugging Face.

## License

Code is released under the [MIT License](LICENSE).

## Author

**Souvik Pramanik**, Research Assistant, North South University, Dhaka, Bangladesh. GitHub: [@pramanik-souvik](https://github.com/pramanik-souvik)
