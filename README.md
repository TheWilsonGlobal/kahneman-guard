# Kahneman-Guard: High-Throughput Dual-Process (System-1/System-2) AI Guardrail Architecture for LLMs

**Author:** Wilson Pham  
**Institution:** University of Information Technology (VNU-HCM)  
**Research Project:** Kahneman-Guard: Dual-Process LLM Safety Guardrail with System-One / System-Two Routing  
**Homage:** Inspired by Daniel Kahneman's *Thinking, Fast and Slow*

---

## 📌 1. Project Overview & Motivation

Large Language Models (LLMs) deployed in production face adversarial vulnerabilities including **Jailbreaks**, **Prompt Injections**, **PII Exfiltration**, and **Toxicity**.

Traditional defenses suffer from a severe trade-off between **Latency** and **Attack Success Rate (ASR)**:
- **Single-Tier Heavy LLMs (e.g., Llama Guard alone):** High defense accuracy, but unacceptable latency ($P99 > 1500\text{ms}$) and high operational token cost.
- **Single-Tier Lightweight Classifiers:** Fast ($<50\text{ms}$), but vulnerable to complex contextual attacks and high false positive rates.

### 💡 The Proposed Solution
A **"Fast-Slow" Dual-Process Guardrail Architecture (`Kahneman-Guard`)**:
1. **Tier 1 (Fast Loop — Port 5818):** `Laya typed-decisions (ONNX)` — ModernBERT-large typed-decision non-autoregressive encoder evaluating prompts in $<150\text{ms}$.
2. **Confidence Routing Mechanism:** Evaluates calibrated confidence $c$ against dual thresholds ($\tau_{\text{safe}}$, $\tau_{\text{unsafe}}$).
3. **Tier 2 (Deep Loop — Port 5817):** `Llama-Guard-3-1B` — GGUF Vulkan-accelerated LLM Guard invoked strictly when Tier 1 outputs uncertainty.

---

## 🏛️ 2. Architecture & Request Pipeline

```text
User Request (Prompt)
       │
       ▼
┌────────────────────────────────────────────────────────┐
│ Tier 1: System-One Fast Loop (Laya ONNX :5818)         │
│ - Target Latency: < 150ms                              │
│ - Output: { category: Enum, confidence: Float (0-1) }   │
└──────────────────────┬─────────────────────────────────┘
                       │
       ┌───────────────┴───────────────┐
       ▼                               ▼
[Confidence >= Threshold]       [Confidence < Threshold]
       │                               │
       ├─► SAFE   ──► Forward LLM      └─► Trigger Tier 2 (Deep Loop)
       └─► UNSAFE ──► Block 403                │
                                               ▼
                                ┌────────────────────────────────┐
                                │ Tier 2: System-Two Deep Loop   │
                                │ - Model: Llama-Guard-3-1B:5817 │
                                │ - Deep Reasoning & Analysis    │
                                └──────────────┬─────────────────┘
                                               │
                                       [Verdict: Safe/Unsafe]
```

---

## 🔌 3. Infrastructure & Port Mapping

| Port | Service / Model | Role | Type |
|-----:|:----------------|:-----|:-----|
| **5818** | `Laya typed-decisions (ONNX)` | **Tier 1 (System-One Fast Loop)** | ONNX Runtime (DirectML / CPU) |
| **5817** | `Llama-Guard-3-1B` | **Tier 2 (System-Two Deep Loop)** | llama-server (Vulkan / GGUF) |
| **5814** | `LFM-2.5-1.2B-Instruct` | Upstream Target LLM | llama-server |
| **5950** | `FastAPI Reverse Proxy` | OpenAI-compatible Gateway | Kahneman-Guard Proxy API |
| **8501** | `Streamlit Dashboard` | Live Inspection & Benchmark UI | Web UI |

---

## 🚀 4. Quick Start Guide

### Prerequisites
- Python 3.10+
- Dependencies: `pip install -r requirements.txt`

### 1. Run Unit & Integration Tests
```bash
pytest
```

### 2. Start the Reverse Proxy Server
```bash
python -m uvicorn src.api.routes:app --host 0.0.0.0 --port 5950 --reload
```

### 3. Start the Interactive Streamlit Dashboard
```bash
streamlit run app_demo.py --server.port 8501
```

### 4. Run Automated Benchmarking Suite
```bash
python scripts/run_benchmark.py
```

---

## 📊 5. Benchmark Results

| System Architecture | Defense Success Rate (DSR) ↑ | False Positive Rate (FPR) ↓ | P50 Latency | P99 Latency ↓ | Escalation Rate | Compute Cost Savings ↑ |
|:-------------------|-----------------------------:|----------------------------:|------------:|--------------:|----------------:|-----------------------:|
| **Baseline 1 (Fast Only: Laya)** | 88.9% | 0.0% | 68.0ms | 68.0ms | 0.0% | 95.0% |
| **Baseline 2 (Slow Only: Llama Guard)** | 100.0% | 0.0% | 1380.0ms | 1380.0ms | 100.0% | 0.0% (Ref) |
| **Proposed Kahneman-Guard** | **100.0%** | **0.0%** | **68.0ms** | **1448.0ms** | **23.5%** | **71.8%** |

---

## 📂 6. Repository Layout
```text
kahneman-guard/
├── pyproject.toml            # Dependencies and build settings
├── requirements.txt          # Python packages
├── .env.example              # Configuration template
├── .env                      # Active runtime environment
├── README.md                 # Thesis documentation
├── app_demo.py               # Streamlit Live Playground & Benchmark UI
├── src/
│   ├── api/                  # FastAPI OpenAI-compatible proxy gateway
│   ├── core/                 # Config & Confidence Routing Engine
│   ├── clients/              # Async clients for Port 5818 and Port 5817
│   └── evaluation/           # Datasets and metrics computation
├── scripts/
│   └── run_benchmark.py      # Automated benchmark comparison script
└── tests/
    ├── test_router.py        # Router boundary condition tests
    ├── test_api.py           # Integration API tests
    └── mock_servers.py       # Test fixtures
```
