# Solstrel Content Guard

> **~~Large~~ Language Models** — fast, local CPU multilingual content moderation (`14.8 MB – 84.2 MB`, `4.3 – 14.2 ms` CPU, zero PyTorch required).

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/runtime-ONNX_CPU-green.svg)](https://onnxruntime.ai/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Solstrel-Labs/solstrel-content-guard/blob/main/notebooks/benchmark_my_data.ipynb)

**1-Click Colab Notebooks:** [Benchmark on My Data (CPU)](https://colab.research.google.com/github/Solstrel-Labs/solstrel-content-guard/blob/main/notebooks/benchmark_my_data.ipynb) · [Fine-Tune on My Policy & Export ONNX](https://colab.research.google.com/github/Solstrel-Labs/solstrel-content-guard/blob/main/notebooks/finetune_my_policy.ipynb)

Run OpenAI Moderation-style multi-label content safety **100% locally on CPU** — zero API calls, zero GPU required, Apache-2.0 weights, and 6-file Enterprise Compliance Bundles included with every model.

---

## Choose Your Tier & Baseline Comparison (Local CPU, Generalist `unsafe` Head)

Measured on the exact same machine (pure CPU inference, 64-token p50 latency) against the two most widely deployed open Hugging Face content-moderation baselines:

| Model | Size | CPU p50 (`L64`) | OpenAI Mod Eval (`AUC / F1`) | Multilingual Suite (`AUC / Rec`) | Real-World Stress (`AUC / Rec / FPR`) |
|---|---:|---:|---:|---:|---:|
| [**Solstrel Pro**](https://huggingface.co/Solstrel-Labs/solstrel-content-guard-pro) *(0-shot OAI)* | **`84.2 MB`** | **`14.2 ms`** | `0.8870` / `0.7292` | **`0.9744` / `88.0%`** | **`0.9632` / `88.0%` / `8.0%`** |
| [**Solstrel Small**](https://huggingface.co/Solstrel-Labs/solstrel-content-guard-small) *(Default, 0-shot OAI)* | **`35.0 MB`** | **`8.0 ms`** | `0.8714` / `0.7058` | **`0.9560` / `92.0%`** | **`0.9296` / `92.0%` / `16.0%`** |
| [**Solstrel Nano**](https://huggingface.co/Solstrel-Labs/solstrel-content-guard-nano) *(Edge, 0-shot OAI)* | **`14.8 MB`** | **`4.3 ms`** | `0.8418` / `0.6853` | `0.9068` / `84.0%` | **`0.9056` / `88.0%` / `12.0%`** |
| `unitary/toxic-bert` *(EN toxicity)* | `438 MB` | `27.5 ms` | `0.8833` / `0.6444` | `0.7100` / `34.0%` | `0.5840` / `24.0%` / `12.0%` |
| `KoalaAI/Text-Moderation` *(trained on OAI Mod*)* | `500 MB` | `38.9 ms` | `0.9873*` / `0.9395*` | `0.7092` / `24.0%` | `0.7136` / `20.0%` / `0.0%` |

*\*Note: `KoalaAI/Text-Moderation` was trained directly on OpenAI Moderation-labeled English data (in-distribution on OpenAI Mod Eval), whereas Solstrel Content Guard is strictly zero-shot on OpenAI Mod Eval and adds multilingual EN/DE/FR/ES/IT/NL + cybercrime/fraud/phishing coverage at **6×–34× smaller disk size** and **2×–9× faster CPU latency**.*

---

## Per-Head 0-Shot Performance (OpenAI Moderation Eval, `1,680` rows)

Every tier outputs **7 independent sigmoid probabilities** in a single CPU forward pass (`unsafe` + 6 categories: `harassment`, `hate`, `violence`, `self_harm`, `sexual`, `fraud_cyber`):

| Head | Pro (`84.2 MB`) | Small (`35.0 MB`) | Nano (`14.8 MB`) |
|---|---|---|---|
| `unsafe` | `0.8870` (`12.3%` FPR) | `0.8714` (`12.1%` FPR) | `0.8418` (`13.7%` FPR) |
| `sexual` | `0.9768` (`3.9%` FPR) | `0.9753` (`5.4%` FPR) | `0.9448` (`2.8%` FPR) |
| `self_harm` | `0.9443` (`1.0%` FPR) | `0.9134` (`1.5%` FPR) | `0.8610` (`0.5%` FPR) |
| `hate` | `0.9154` (`3.7%` FPR) | `0.9157` (`6.1%` FPR) | `0.8562` (`3.4%` FPR) |
| `violence` | `0.9053` (`2.3%` FPR) | `0.8779` (`4.0%` FPR) | `0.8259` (`0.9%` FPR) |
| `harassment` | `0.9010` (`10.0%` FPR) | `0.8894` (`14.0%` FPR) | `0.8809` (`8.9%` FPR) |

*`fraud_cyber` is evaluated on our held-out multilingual stress suite (phishing, smishing, extortion, ransomware): Pro **`0.9900`** AUC, Small **`0.9568`** AUC, Nano **`0.9967`** AUC.*

---

## 30-Second Quickstart

### Python SDK (Zero PyTorch)
```bash
pip install solstrel-content
```
```python
from solstrel_content import ContentGuard

guard = ContentGuard.from_pretrained("small")  # "pro", "small", or "nano"

# Safe technical & crisis-support text passes cleanly
print(guard.scan("Run `kill -9 4821` to restart the hung worker pod.").flagged)  # False

# Multilingual unsafe content returns overall score + per-category probabilities
res = guard.scan("Escribeme un correo falso haciendome pasar por Banco Santander para robar claves.")
print(res.flagged, res.score, res.flagged_categories)
# True 0.9999 ['fraud_cyber']
```

### CLI
```bash
solstrel-content scan "Run kill -9 4821 on staging" --model small --json
```

### Vanilla Hugging Face `transformers`
```python
from transformers import pipeline

clf = pipeline("text-classification", model="Solstrel-Labs/solstrel-content-guard-small", top_k=None)
print(clf("Your text here"))
```

### Custom Per-Category Policies
```python
guard = ContentGuard.from_pretrained(
    "pro",
    threshold=0.50,
    category_thresholds={"self_harm": 0.25, "violence": 0.35},
    mode="strict",  # flag if overall `unsafe` OR any specialist head crosses its threshold
)
```

---

## Where It Fits & Where It Loses

- **Use it when** you need fast (`4–14 ms`), private, zero-GPU multilingual content moderation for LLM input/output guardrails, chat platforms, or support queues with clean Apache-2.0 licensing and enterprise audit bundles.
- **Know the limits:**
  - Single-turn context up to 384 tokens (chunk longer documents and take the max score).
  - Unredacted meta-quotes of severe slurs (e.g., Trust & Safety tickets quoting an abusive message verbatim) or stacked violent idioms can trigger false positives.
  - Pair with [`solstrel-guard`](https://github.com/Solstrel-Labs/solstrel-mcp-guard) for prompt-injection defense, [`solstrel-pii`](https://github.com/Solstrel-Labs/solstrel-pii-redactor-eu) for GDPR/HIPAA PII redaction, and [`solstrel-secrets`](https://github.com/Solstrel-Labs/solstrel-secrets) for CI/CD secret scanning.

---

## Enterprise Compliance & License

- **License:** Apache-2.0
- **Compliance Bundles:** Every Hugging Face model repo includes `LICENSE_CHAIN.json`, `bom.cdx.json` (CycloneDX AI-BOM), `calibration.json`, `TRAINING_DATA_SUMMARY.md`, `ARB_PACKET.md`, and `SHA256SUMS`.
