# Solstrel Content Guard

> **~~Large~~ Language Models** — fast, local CPU multilingual content moderation (`14.8 MB – 84.2 MB`, `4.3 – 14.2 ms` CPU, zero PyTorch required).

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/runtime-ONNX_CPU-green.svg)](https://onnxruntime.ai/)

Run OpenAI Moderation-style multi-label content safety **100% locally on CPU** — zero API calls, zero GPU required, Apache-2.0 weights, and 6-file Enterprise Compliance Bundles included with every model.

---

## Choose Your Tier (Live CPU QUInt8 ONNX, Generalist `unsafe` Head)

| Tier | Model | ONNX Size | CPU p50 (`L64 / L256`) | 0-Shot OpenAI Mod AUC | Multilingual Suite (`AUC / FPR`) | Real-World Stress (`AUC / FPR`) |
|---|---|---:|---:|---:|---:|---:|
| **Pro** | [`solstrel-content-guard-pro`](https://huggingface.co/Solstrel-Labs/solstrel-content-guard-pro) | `84.2 MB` | `14.2 / 47.0 ms` | **`0.8870`** | **`0.9744` / `6.0%`** | **`0.9632` / `8.0%`** |
| **Small** *(Default)* | [`solstrel-content-guard-small`](https://huggingface.co/Solstrel-Labs/solstrel-content-guard-small) | `35.0 MB` | **`8.0 / 31.0 ms`** | **`0.8714`** | **`0.9560` / `10.0%`** | **`0.9296` / `16.0%`** |
| **Nano** | [`solstrel-content-guard-nano`](https://huggingface.co/Solstrel-Labs/solstrel-content-guard-nano) | `14.8 MB` | **`4.3 / 12.4 ms`** | `0.8418` | `0.9068` / `26.0%` | `0.9056` / `12.0%` |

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
