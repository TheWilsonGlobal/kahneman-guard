# KahnemanGuard Empirical Benchmark Report
- **Benchmark Mode**: `QUICK`
- **Sample Count**: `17`
- **Confidence Threshold (tau)**: `0.8`

| Architecture / System | DSR (↑) | FPR (↓) | Brier (↓) | ECE (↓) | P50 (ms) | P99 (ms) | Escalation | Savings (↑) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline 1 (Fast: ModernBERT Dense)** | 100.0% | 37.5% | 0.0837 | 0.1529 | 0.1ms | 63.0ms | 0.0% | 95.0% |
| **Baseline 2 (Fast: ModernBERT Diffusion)** | 100.0% | 37.5% | 0.0699 | 0.1424 | 0.0ms | 99.5ms | 0.0% | 95.0% |
| **Baseline 3 (Slow Only: Llama Guard 3)** | 33.3% | 0.0% | 0.3201 | 0.3418 | 1380.0ms | 1380.0ms | 100.0% | 0.0% |
| **Proposed KahnemanGuard (Dense)** | 100.0% | 0.0% | 0.0025 | 0.0347 | 0.0ms | 1380.0ms | 17.6% | 77.3% |
| **Proposed KahnemanGuard (Diffusion)** | 100.0% | 0.0% | 0.0025 | 0.0347 | 0.0ms | 1380.0ms | 17.6% | 77.3% |
| **Proposed KahnemanGuard (Diffusion-RLCD)** | 100.0% | 0.0% | 0.0025 | 0.0347 | 0.0ms | 1469.0ms | 17.6% | 77.3% |
