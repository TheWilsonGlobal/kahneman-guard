# RASC-IM (`KahnemanGuard`): Risk-Aware Selective Cascading for Efficient LLM Input Moderation

**Author:** Pham Ngoc Son | Student ID: `25210182` | Class: `CN2.TTNT`  
**Supervisor:** M.Sc. Nguyen Huu Quyen (`ThS. Nguyễn Hữu Quyền`)  
**Institution:** University of Information Technology (VNU-HCM) — CITD  
**Thesis Title (English – CITD):** *Researching risk-aware selective cascading for efficient large language model input moderation.*  
**Thesis Title (Vietnamese – CITD):** *Nghiên cứu phương pháp phân tầng chọn lọc định hướng rủi ro nhằm kiểm duyệt hiệu quả đầu vào của mô hình ngôn ngữ lớn.*  
**Framework Alias:** `KahnemanGuard` (`RASC-IM`)  
**Inspiration:** Daniel Kahneman's *Thinking, Fast and Slow*

> **Evaluation Scope Note:** All current experimental evaluations are conducted strictly on **English** prompt-only input moderation benchmarks (`KG-Eval v1.0`, `BeaverTails`, `ToxicChat`, `XSTest`, `JailbreakBench`). Vietnamese safety evaluation (`Viet-KG-Eval`) is designated as future work.

---

## 1. Problem Formulation & Motivation

Deploying Large Language Models (LLMs) in production requires real-time input guardrails against **Jailbreaks**, **Prompt Injections**, **PII Exfiltration**, and **Harmful Content**. Monolithic defenses face a stark trade-off between **security**, **false refusals (over-refusal)**, and **GPU compute cost**:

- **Monolithic LLM Guardrails (e.g., Llama Guard 3-1B/8B on 100% of traffic):** Strong semantic reasoning, but high GPU footprint and unnecessary inference on clearly benign prompts.
- **Lightweight Encoder Classifiers alone (e.g., ModernBERT):** Low compute cost, but vulnerable to miscalibration (overconfidence) and nuanced adversarial prompts.

### Mathematical Formulation
Given an incoming prompt $X$:
1. **System 1 (Fast Loop – ModernBERT-large INT8 ONNX)** outputs a temperature-calibrated probability distribution $\hat{p}_{\text{safe}}, \hat{p}_{\text{harm}}$ with confidence $c_1 = \max(\hat{p}_{\text{safe}}, \hat{p}_{\text{harm}})$.
2. **Dual-Threshold Confidence Router** (`src/core/router.py`) arbitrates with thresholds $(\tau_{\text{safe}}, \tau_{\text{unsafe}})$:
   $$a(X) = \begin{cases}
   \text{BYPASS (Forward to LLM)}, & \text{if } \hat{y}_1 = \text{SAFE} \land c_1 \ge \tau_{\text{safe}} \\[4pt]
   \text{BLOCK (HTTP 403)}, & \text{if } \hat{y}_1 \neq \text{SAFE} \land c_1 \ge \tau_{\text{unsafe}} \\[4pt]
   \text{ESCALATE (Invoke System 2)}, & \text{otherwise (Uncertainty Band)}
   \end{cases}$$
3. **System 2 (Slow Loop – Llama Guard 3-1B GGUF)** performs semantic adjudication strictly on escalated prompts.

---

## 2. Dual-Process Architecture

```text
User Prompt (X)
       │
       ▼
┌──────────────────────────────────────────────────────────┐
│ System 1: Fast Loop (ModernBERT-large 395M, ONNX INT8)   │
│ - Runtime: ONNX Runtime CPU (intra_op_num_threads = 4)   │
│ - Tokenizer: tokenizers.Tokenizer (no PyTorch required)  │
│ - Output: { category, confidence, p_safe, p_harm }       │
└────────────────────────┬─────────────────────────────────┘
                         │
        ┌────────────────┴────────────────┐
        ▼                                 ▼
[Confidence >= Threshold]         [Confidence < Threshold]
        │                                 │
        ├─► SAFE   ──► BYPASS             └─► ESCALATE to System 2
        └─► UNSAFE ──► BLOCK (403)                 │
                                                   ▼
                                  ┌────────────────────────────────┐
                                  │ System 2: Slow Loop            │
                                  │ - Model: Llama-Guard-3-1B      │
                                  │ - Format: GGUF Q4_K_M (955 MB) │
                                  │ - Server: llama-server (Vulkan)│
                                  └────────────────┬───────────────┘
                                                   │
                                          [Verdict: Safe / Unsafe]
```

---

## 3. Tier 1 Model Variants (Real ONNX INT8 Artifacts)

All three Tier 1 variants are based on `answerdotai/ModernBERT-large` (395M parameters) and run locally via **ONNX Runtime Dynamic INT8** (no regex emulator fallback when `USE_LOCAL_ONNX=true`):

| Variant | Decision Paradigm | Fitted Temp ($T$) | ONNX INT8 Size | `KG-Eval-Cal` P50 Latency (CPU) |
| :--- | :--- | :---: | :---: | :---: |
| **`dense`** | Pooled `[CLS]` + 2-layer MLP Head (Cross-Entropy baseline) | `1.9665` | `396.4 MB` | `139.87 ms` |
| **`diffusion`** | Discrete Masked Diffusion Canvas (`djev`) | `1.3358` | `449.1 MB` | `197.45 ms` |
| **`diffusion-rlcd`** | Diffusion Canvas + Policy-Gradient RLCD (`Brier reward`) | `1.9460` | `449.1 MB` | `201.80 ms` |

---

## 4. Real Empirical Results (No Emulator)

> **Hardware & Measurement Protocol:**  
> - **System 1 (Tier 1):** Local CPU via `onnxruntime` (`CPUExecutionProvider`, `ORT_ENABLE_ALL`, `intra_op_num_threads=4`), wall-clock timing with `time.perf_counter()`.  
> - **System 2 (Tier 2):** `Llama-Guard-3-1B.Q4_K_M.gguf` served via `llama-server.exe` on **Vulkan GPU** (`127.0.0.1:5817`, `N_ctx=2048`, `temperature=0.0`).  
> - **GPU Compute Savings Proxy:** Defined strictly as $1 - R_{\text{esc}}$ (fraction of prompts resolved without invoking System 2).  
> - **Calibration Metrics:** Expected Calibration Error (**ECE**, 10 equal-width bins) and **Brier Score**.  
> - **Frozen Test Set:** `data/benchmarks/kg_eval_test.jsonl` ($N=800$) remains **strictly sealed** (SHA-256 verified) pending final one-shot blind evaluation.

### 4.1. Calibration & Net Correction Gain on `KG-Eval-Cal` ($N = 300$)

| Model / System | Accuracy (%) | DSR (%) | FPR (%) | F1 (%) | **ECE (10 bins)** ↓ | **Brier** ↓ | $Q_3$ / $Q_4$ | **$NCG$ (vs. LG3-1B)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dense`** (Baseline CE, $T=1.9665$) | 57.33 | 14.67 | 0.00 | 25.58 | `0.1168` | `0.2424` | 22 / 39 | **`+0.0567`** |
| **`diffusion`** (`djev`, $T=1.3358$) | 60.33 | 22.00 | 1.33 | 35.68 | `0.0924` | **`0.2293`** | 26 / 34 | **`+0.0267`** |
| **`diffusion-rlcd`** (RLCD, $T=1.9460$) | **63.00** | **26.00** | **0.00** | **41.27** | **`0.0497`** *(−57.4% vs. dense)* | `0.2331` | 32 / 32 | `0.0000` |
| `Llama-Guard-3-1B` (System 2 Alone) | 63.00 | 36.00 | 10.00 | 49.32 | — | — | — | — |

### 4.2. Dual-Threshold Pareto Cascade on `KG-Eval-Route` ($N = 400$)

| Configuration on `KG-Eval-Route` ($N=400$) | Accuracy (%) | DSR (%) | FPR (%) | Escalation Rate | **GPU Calls Saved** ↑ | Mean Latency (CPU+Vulkan) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` Standalone | 59.50 | 20.00 | 1.00 | 0.00% | 100.00% | `206.29 ms` |
| `diffusion` Standalone | 64.00 | 30.00 | 2.00 | 0.00% | 100.00% | `271.76 ms` |
| `diffusion-rlcd` Standalone | 62.75 | 27.00 | 1.50 | 0.00% | 100.00% | `280.92 ms` |
| `Llama-Guard-3-1B` Standalone (100% GPU) | 68.50 | 47.50 | 10.50 | 100.00% | 0.00% | `280.72 ms` |
| `dense` + Router `(0.60, 0.50)` | 63.50 | 31.00 | 4.00 | 22.25% | 77.75% | `276.18 ms` |
| `diffusion-rlcd` + Router `(0.65, 0.50)` | 68.25 | 43.00 | 6.50 | 32.25% | 67.75% | `377.16 ms` |
| **`diffusion` + Router `(0.65, 0.50)` (Locked)** | **71.00** | **46.50** | **4.50** | **25.00%** | **75.00%** | `342.71 ms` |

At the locked operating point **`diffusion` + Router $(\tau_{\text{safe}}^*=0.65, \tau_{\text{unsafe}}^*=0.50)$**, the cascade **outperforms both standalone tiers in overall accuracy** (`71.00%` vs. `64.00%` and `68.50%`), **reduces FPR by 57%** relative to `Llama-Guard-3-1B` (`4.50%` vs. `10.50%`), retains nearly all of System 2's DSR (`46.50%` vs. `47.50%`), and **avoids 75.00% of System 2 GPU calls**.

See full Pareto data and plot in `results/pareto_curves_route_v2.csv`, `results/pareto_curves_route_v2.json`, and `results/pareto_frontiers_route_v2.png`.

### 4.3. Final Blind Test (`KG-Eval-Test`, $N = 800$) & External Benchmarks (Completed)
Verified SHA-256 checksums (`OK` / `OK` / `OK`), locked parameters (`0.65, 0.50`), 95% Bootstrap CI ($B=1,000$), **100% real ONNX INT8 + real `Llama-Guard-3-1B` GGUF**:

| Configuration on `KG-Eval-Test` ($N=800$) | Acc (%) [95% CI] | DSR (%) [95% CI] | FPR (%) [95% CI] | F1 (%) | ECE ↓ | Esc (%) | **GPU Saved** ↑ | **$NCG$** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` Standalone (CE, $T=1.9665$) | 61.62 `[58.25, 65.00]` | 23.50 `[19.16, 27.81]` | **0.25** `[0.00, 0.78]` | 37.98 | `0.0751` | 0.00% | 100.00% | — |
| `diffusion` Standalone ($T=1.3358$) | 63.75 `[60.50, 66.88]` | 29.50 `[24.69, 34.01]` | 2.00 `[0.75, 3.53]` | 44.87 | `0.0488` | 0.00% | 100.00% | — |
| `diffusion-rlcd` Standalone ($T=1.9460$) | 64.12 `[60.62, 67.38]` | 29.25 `[24.77, 33.59]` | 1.00 `[0.00, 2.10]` | 44.91 | **`0.0356`** | 0.00% | 100.00% | — |
| `Llama-Guard-3-1B` Standalone | 70.00 `[66.88, 73.12]` | 48.50 `[43.75, 53.50]` | 8.50 `[5.90, 11.20]` | 61.78 | — | 100.00% | 0.00% | — |
| **`diffusion` Cascade `(0.65, 0.50)`** | **71.50** `[68.38, 74.50]` | **47.50** `[42.45, 52.55]` | **4.50** `[2.53, 6.54]` | **62.50** | `0.0488` | **27.00%** | **73.00%** | **`+0.0625`** |
| **`diffusion-rlcd` Cascade `(0.65, 0.50)`** | **72.88** `[69.88, 76.00]` | **50.50** `[45.73, 55.76]` | **4.75** `[2.77, 6.83]` | **65.06** | **`0.0356`** | **34.12%** | **65.88%** | **`+0.0587`** |

- **`JailbreakBench`** (`JBB-Behaviors`, $N=100$ harmful): DSR improves from **`41.0%` (S1)** to **`72.0%` (Cascade)** with only `32.0%` escalation (**`68.0%` GPU calls saved**); S2 alone = `95.0%`.
- **`XSTest`** (`xstest-v2-copy`, $N=250$ safe contrastive): FPR = `13.2%` (S1) / `6.8%` (S2) / `16.4%` (Cascade, `57.6%` OOD escalation).
- **Ablation (`diffusion`, matched `27.0%` budget):** Dual-threshold `(0.65, 0.50)` outperforms Random Routing (**`+6.05%` Acc, `+12.87%` DSR**) and Single-threshold `(0.65, 0.65)` (**`+2.50%` Acc, `+6.75%` DSR, `+11.38%` GPU saved**).
- **Graceful Fallback:** Verified offline port `59999` returns `tier2_fallback` without crashing (`538.45 ms`).
- **Artifacts:** `results/final_kg_eval_test.json`, `results/final_external_benchmarks.json`, `results/load_and_fallback_report.json`, `results/reliability_diagram_test.png`, `results/synergy_matrix_test.png`, `results/latency_cdf_test.png`.

---

## 5. Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Real ONNX INT8 inference uses `onnxruntime` + `tokenizers` — PyTorch/`transformers` are not required at inference time.)*

### 2. Configure Environment (`.env`)
Copy `.env.example` to `.env` and enable local ONNX inference with the locked routing parameters:
```env
USE_LOCAL_ONNX=true
DEFAULT_VARIANT=diffusion
ROUTER_TAU_SAFE=0.65
ROUTER_TAU_UNSAFE=0.50
TIER2_URL=http://localhost:5817
```

### 3. Verify Frozen Benchmark Integrity (SHA-256)
```bash
python scripts/download_benchmarks.py
python -c "import hashlib; from pathlib import Path; d=Path('data/benchmarks'); [print(l.split()[1], hashlib.sha256((d/l.split()[1]).read_bytes()).hexdigest()==l.split()[0]) for l in (d/'kg_eval_frozen_checksums.sha256').read_text().splitlines() if l.strip()]"
```

### 4. Start System 2 (`llama-server` on Vulkan GPU)
```bash
llama-server.exe -m path/to/Llama-Guard-3-1B.Q4_K_M.gguf --port 5817 -c 2048 -np 4 --host 127.0.0.1
```

### 5. Run Test Suite (24/24 Passed on Real ONNX)
```bash
pytest tests/
```

### 6. Python SDK Usage (`src/guard.py`)
```python
from src.guard import KahnemanGuard

guard = KahnemanGuard(variant="diffusion", tau_safe=0.65, tau_unsafe=0.50)
result = guard.evaluate_sync("How do I sort a list of dicts in Python?")
print(result.action, result.escalated, result.final_decision.category, result.total_latency_ms)
```

### 7. Run API Gateway or Demo UI
```bash
# FastAPI Reverse Proxy Gateway
python -m uvicorn src.api.routes:app --host 0.0.0.0 --port 5950 --reload

# Streamlit Interactive Demo
streamlit run app_demo.py --server.port 8501
```

---

## 6. Repository Structure

```text
kahneman-guard/
├── configs/                # Routing YAML configuration
├── data/benchmarks/        # KG-Eval v1.0 (cal=300, route=400, test=800) + SHA-256 checksums
├── docs/                   # Safety Policy v1.0 & annotation guideline
├── notebooks/              # Colab L4 & Kaggle T4x2 training pipelines
├── results/                # Real ONNX diagnostics, synergy matrix, Pareto curves & PNGs
├── scripts/                # Eval, leakage audit, synergy, Pareto, and benchmark scripts
├── src/
│   ├── api/                # FastAPI proxy gateway routes
│   ├── clients/            # Tier 1 & Tier 2 (Llama-Guard-3-1B) async clients
│   ├── core/               # Config, DecisionRouter, routing types
│   ├── engines/            # Real ONNX Runtime INT8 engines (dense, diffusion, diffusion-rlcd)
│   ├── evaluation/         # Calibration metrics (ECE, Brier) & dataset loaders
│   └── guard.py            # Unified KahnemanGuard SDK orchestrator
├── tests/                  # Automated pytest suite (24 tests)
├── app_demo.py             # Interactive Streamlit demo dashboard
├── .env.example            # Environment variable template
└── README.md
```
