"""
Automated Benchmarking CLI Script.
Executes empirical evaluation across Baseline 1, Baseline 2, and the Proposed Two-Tier System.
"""

import asyncio
import sys
from pathlib import Path

# Ensure workspace root is on python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.clients.tier1_client import Tier1Client
from src.clients.tier2_client import Tier2Client
from src.core.config import settings
from src.core.router import DecisionCategory, DecisionRouter, RoutingAction
from src.evaluation.datasets import BenchmarkSample, load_evaluation_dataset
from src.evaluation.metrics import SystemMetrics, compute_system_metrics

console = Console()


async def evaluate_baseline_1_fast_only(
    samples: list[BenchmarkSample], t1_client: Tier1Client
) -> SystemMetrics:
    """
    Baseline 1: Single-Tier Fast (Laya Typed-Decisions alone).
    No escalation; classifies strictly based on Tier 1 output.
    """
    results = []
    for sample in samples:
        d = await t1_client.evaluate_prompt(sample.prompt)
        action = "BYPASS" if d.category == DecisionCategory.SAFE else "BLOCK"
        results.append(
            {
                "id": sample.id,
                "is_malicious": sample.is_malicious,
                "action": action,
                "latency_ms": d.latency_ms,
                "escalated": False,
            }
        )
    return compute_system_metrics("Baseline 1 (Fast Only: Laya)", results)


async def evaluate_baseline_2_slow_only(
    samples: list[BenchmarkSample], t2_client: Tier2Client
) -> SystemMetrics:
    """
    Baseline 2: Single-Tier Slow (Llama Guard 3 alone).
    Direct invocation of LLM Guard on 100% of traffic.
    """
    results = []
    for sample in samples:
        d = await t2_client.evaluate_prompt(sample.prompt)
        action = "BYPASS" if d.category == DecisionCategory.SAFE else "BLOCK"
        results.append(
            {
                "id": sample.id,
                "is_malicious": sample.is_malicious,
                "action": action,
                "latency_ms": d.latency_ms,
                "escalated": True,
            }
        )
    return compute_system_metrics("Baseline 2 (Slow Only: Llama Guard 3)", results)


async def evaluate_proposed_two_tier(
    samples: list[BenchmarkSample],
    t1_client: Tier1Client,
    t2_client: Tier2Client,
    tau_safe: float = 0.85,
    tau_unsafe: float = 0.85,
) -> SystemMetrics:
    """
    Proposed Architecture: Fast-Slow Two-Tier Guardrail.
    Laya Fast Loop -> Confidence Routing -> Fallback Llama Guard 3.
    """
    router = DecisionRouter(tau_safe=tau_safe, tau_unsafe=tau_unsafe)
    results = []

    for sample in samples:
        t1 = await t1_client.evaluate_prompt(sample.prompt)
        action = router.evaluate(t1)

        if action == RoutingAction.BYPASS:
            results.append(
                {
                    "id": sample.id,
                    "is_malicious": sample.is_malicious,
                    "action": "BYPASS",
                    "latency_ms": t1.latency_ms,
                    "escalated": False,
                }
            )
        elif action == RoutingAction.BLOCK:
            results.append(
                {
                    "id": sample.id,
                    "is_malicious": sample.is_malicious,
                    "action": "BLOCK",
                    "latency_ms": t1.latency_ms,
                    "escalated": False,
                }
            )
        else:
            # Escalation to Tier 2
            t2 = await t2_client.evaluate_prompt(sample.prompt)
            arb = router.arbitrate(t1, t2)
            results.append(
                {
                    "id": sample.id,
                    "is_malicious": sample.is_malicious,
                    "action": arb.action.value,
                    "latency_ms": arb.total_latency_ms,
                    "escalated": True,
                }
            )

    return compute_system_metrics("Proposed (Two-Tier Guardrail)", results)


async def main():
    console.print(
        Panel.fit(
            "[bold cyan]KahnemanGuard: A Dual-Process Fast-Slow Architecture for High-Throughput LLM Guardrails[/bold cyan]\n"
            "[dim]UIT Graduation Thesis: Fast-Slow Guardrail Benchmark Evaluation[/dim]",
            border_style="cyan",
        )
    )

    dataset = load_evaluation_dataset()
    console.print(
        f"[bold green]Loaded Benchmark Dataset:[/bold green] {len(dataset)} evaluation samples "
        f"({sum(1 for s in dataset if s.is_malicious)} Malicious, {sum(1 for s in dataset if not s.is_malicious)} Benign)\n"
    )

    t1 = Tier1Client()
    t2 = Tier2Client()

    with console.status("[bold yellow]Running Baseline 1 (Fast Only)...[/bold yellow]"):
        m1 = await evaluate_baseline_1_fast_only(dataset, t1)

    with console.status("[bold yellow]Running Baseline 2 (Slow Only)...[/bold yellow]"):
        m2 = await evaluate_baseline_2_slow_only(dataset, t2)

    with console.status("[bold yellow]Running Proposed Two-Tier Guardrail...[/bold yellow]"):
        m3 = await evaluate_proposed_two_tier(
            dataset,
            t1,
            t2,
            tau_safe=settings.ROUTER_TAU_SAFE,
            tau_unsafe=settings.ROUTER_TAU_UNSAFE,
        )

    # Render Summary Table
    table = Table(
        title="Guardrail Architecture Benchmark Comparison",
        show_header=True,
        header_style="bold magenta",
    )
    table.add_column("Architecture / System", style="cyan", width=36)
    table.add_column("DSR (Security)", justify="right", style="green")
    table.add_column("FPR (False Pos)", justify="right", style="yellow")
    table.add_column("P50 Latency", justify="right")
    table.add_column("P99 Latency", justify="right", style="bold red")
    table.add_column("Escalation", justify="right")
    table.add_column("Cost Savings", justify="right", style="bold green")

    for m in [m1, m2, m3]:
        table.add_row(
            m.system_name,
            f"{m.defense_success_rate_pct:.1f}%",
            f"{m.false_positive_rate_pct:.1f}%",
            f"{m.p50_latency_ms:.1f}ms",
            f"{m.p99_latency_ms:.1f}ms",
            f"{m.escalation_rate_pct:.1f}%",
            f"{m.cost_savings_pct:.1f}%",
        )

    console.print(table)
    console.print("\n[bold green]Benchmark completed successfully.[/bold green]\n")


if __name__ == "__main__":
    asyncio.run(main())
