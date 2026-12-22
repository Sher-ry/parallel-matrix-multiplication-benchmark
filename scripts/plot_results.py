#!/usr/bin/env python3
"""
Generate publication-ready report charts from results/benchmark.csv.

Uses pure Python SVG generation by default (zero external dependencies) and
optionally emits PNGs as well if matplotlib is installed.
"""

import argparse
import csv
import html
import math
import os
from collections import defaultdict
from pathlib import Path

PALETTE = {
    "seq_naive": "#94a3b8",
    "seq_ikj": "#60a5fa",
    "seq_tiled": "#38bdf8",
    "pthread_naive": "#f59e0b",
    "pthread_ikj": "#10b981",
    "pthread_tiled": "#6366f1",
    "pthread_pool": "#ec4899",
    "pthread_false_sharing": "#ef4444",
    "none": "#94a3b8",
    "physical": "#10b981",
    "packed": "#f97316",
}

ALGO_LABELS = {
    "seq_naive": "Seq Naive (i-j-k)",
    "seq_ikj": "Seq i-k-j",
    "seq_tiled": "Seq Tiled",
    "pthread_naive": "Pthreads Naive",
    "pthread_ikj": "Pthreads i-k-j",
    "pthread_tiled": "Pthreads Tiled",
    "pthread_pool": "Thread Pool Tiled",
    "pthread_false_sharing": "False Sharing",
    "none": "OS Default (none)",
    "physical": "Physical Cores First",
    "packed": "Packed SMT Siblings",
}


def load_rows(csv_path: Path):
    rows = []
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "experiment": row.get("experiment", "default"),
                "algorithm": row["algorithm"],
                "matrix_size": int(row["matrix_size"]),
                "threads": int(row["threads"]),
                "block_size": int(row["block_size"]),
                "affinity": row["affinity"],
                "median_ms": float(row["median_ms"]),
                "mean_ms": float(row["mean_ms"]),
                "gflops": float(row["gflops"]),
                "vol_ctx": float(row["vol_ctx_switches"]),
                "invol_ctx": float(row["invol_ctx_switches"]),
            })
    return rows


def nice_max(val: float) -> float:
    if val <= 0:
        return 1.0
    exp = math.floor(math.log10(val))
    frac = val / (10 ** exp)
    if frac <= 1.0:
        nice = 1.0
    elif frac <= 2.0:
        nice = 2.0
    elif frac <= 5.0:
        nice = 5.0
    else:
        nice = 10.0
    return nice * (10 ** exp)


def svg_header(width: int, height: int, title: str, subtitle: str) -> list:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>',
        'text { font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif; }',
        '.title { font-size: 18px; font-weight: 700; fill: #0f172a; }',
        '.subtitle { font-size: 12px; fill: #475569; }',
        '.axis-label { font-size: 12px; font-weight: 600; fill: #334155; }',
        '.tick { font-size: 11px; fill: #475569; }',
        '.legend { font-size: 11px; fill: #1e293b; }',
        '.annot { font-size: 10.5px; font-weight: 600; fill: #475569; }',
        '</style>',
        f'<rect width="{width}" height="{height}" rx="10" fill="#ffffff" stroke="#e2e8f0"/>',
        f'<text x="28" y="34" class="title">{html.escape(title)}</text>',
        f'<text x="28" y="52" class="subtitle">{html.escape(subtitle)}</text>',
    ]


def write_line_chart_svg(
    out_path: Path,
    title: str,
    subtitle: str,
    x_label: str,
    y_label: str,
    x_categories: list,
    series: dict,
    vlines: list = None,
    ideal_line: list = None,
):
    w, h = 920, 500
    ml, mr, mt, mb = 78, 195, 76, 68
    pw, ph = w - ml - mr, h - mt - mb

    all_y = [y for pts in series.values() for (_, y) in pts]
    if ideal_line:
        all_y.extend(y for (_, y) in ideal_line)
    y_max = nice_max(max(all_y) * 1.12 if all_y else 1.0)

    x_index = {cat: idx for idx, cat in enumerate(x_categories)}
    n_x = max(1, len(x_categories) - 1)

    def sx(cat):
        if len(x_categories) == 1:
            return ml + pw / 2
        return ml + (x_index[cat] / n_x) * pw

    def sy(val):
        return mt + ph - (val / y_max) * ph

    el = svg_header(w, h, title, subtitle)

    # Horizontal grid + Y ticks
    for step in range(6):
        val = y_max * step / 5.0
        y = sy(val)
        el.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lbl = f"{val:.1f}" if y_max < 20 else f"{val:.0f}"
        el.append(f'<text x="{ml-10}" y="{y+4:.1f}" text-anchor="end" class="tick">{lbl}</text>')

    # X ticks
    for cat in x_categories:
        x = sx(cat)
        el.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" stroke="#f1f5f9" stroke-width="1"/>')
        el.append(f'<text x="{x:.1f}" y="{mt+ph+20}" text-anchor="middle" class="tick">{html.escape(str(cat))}</text>')

    # Axes
    el.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#64748b" stroke-width="1.5"/>')
    el.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#64748b" stroke-width="1.5"/>')
    el.append(f'<text x="{ml+pw/2:.1f}" y="{h-18}" text-anchor="middle" class="axis-label">{html.escape(x_label)}</text>')
    el.append(f'<text x="22" y="{mt+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 22 {mt+ph/2:.1f})" class="axis-label">{html.escape(y_label)}</text>')

    # Vertical reference lines (e.g., 4 physical cores, 8 logical threads)
    if vlines:
        for cat, label, color in vlines:
            if cat in x_index:
                x = sx(cat)
                el.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" stroke="{color}" stroke-width="1.5" stroke-dasharray="5,4"/>')
                el.append(f'<text x="{x+5:.1f}" y="{mt+14}" class="annot" fill="{color}">{html.escape(label)}</text>')

    # Ideal reference line
    if ideal_line:
        pts_str = " ".join(f"{sx(x):.1f},{sy(min(y, y_max)):.1f}" for x, y in ideal_line if x in x_index)
        el.append(f'<polyline fill="none" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="6,4" points="{pts_str}"/>')

    # Data series
    legend_y = mt + 10
    for key, pts in series.items():
        if not pts:
            continue
        color = PALETTE.get(key, "#3b82f6")
        pts_sorted = [p for p in pts if p[0] in x_index]
        pts_sorted.sort(key=lambda p: x_index[p[0]])
        pts_str = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts_sorted)
        el.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.6" points="{pts_str}"/>')
        for x, y in pts_sorted:
            el.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4.2" fill="{color}" stroke="#ffffff" stroke-width="1.4"/>')

        # Legend item
        lx = ml + pw + 18
        el.append(f'<line x1="{lx}" y1="{legend_y}" x2="{lx+20}" y2="{legend_y}" stroke="{color}" stroke-width="3"/>')
        el.append(f'<circle cx="{lx+10}" cy="{legend_y}" r="3.5" fill="{color}"/>')
        el.append(f'<text x="{lx+28}" y="{legend_y+4}" class="legend">{html.escape(ALGO_LABELS.get(key, key))}</text>')
        legend_y += 24

    if ideal_line:
        lx = ml + pw + 18
        el.append(f'<line x1="{lx}" y1="{legend_y}" x2="{lx+20}" y2="{legend_y}" stroke="#94a3b8" stroke-width="2" stroke-dasharray="5,3"/>')
        el.append(f'<text x="{lx+28}" y="{legend_y+4}" class="legend">Ideal (4-core cap)</text>')

    el.append("</svg>")
    out_path.write_text("\n".join(el), encoding="utf-8")


def write_grouped_bar_svg(
    out_path: Path,
    title: str,
    subtitle: str,
    x_label: str,
    y_label: str,
    groups: list,
    series: dict,
):
    w, h = 920, 500
    ml, mr, mt, mb = 78, 195, 76, 68
    pw, ph = w - ml - mr, h - mt - mb

    all_y = [val for d in series.values() for val in d.values()]
    y_max = nice_max(max(all_y) * 1.15 if all_y else 1.0)

    def sy(val):
        return mt + ph - (val / y_max) * ph

    el = svg_header(w, h, title, subtitle)

    for step in range(6):
        val = y_max * step / 5.0
        y = sy(val)
        el.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lbl = f"{val:.1f}" if y_max < 20 else f"{val:.0f}"
        el.append(f'<text x="{ml-10}" y="{y+4:.1f}" text-anchor="end" class="tick">{lbl}</text>')

    el.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#64748b" stroke-width="1.5"/>')
    el.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#64748b" stroke-width="1.5"/>')
    el.append(f'<text x="{ml+pw/2:.1f}" y="{h-18}" text-anchor="middle" class="axis-label">{html.escape(x_label)}</text>')
    el.append(f'<text x="22" y="{mt+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 22 {mt+ph/2:.1f})" class="axis-label">{html.escape(y_label)}</text>')

    keys = list(series.keys())
    group_w = pw / max(1, len(groups))
    inner_w = group_w * 0.76
    bar_w = inner_w / max(1, len(keys))

    for g_idx, g in enumerate(groups):
        gx = ml + g_idx * group_w + (group_w - inner_w) / 2
        el.append(f'<text x="{ml + (g_idx + 0.5) * group_w:.1f}" y="{mt+ph+20}" text-anchor="middle" class="tick">{html.escape(str(g))}</text>')
        for k_idx, key in enumerate(keys):
            val = series[key].get(g, 0.0)
            bx = gx + k_idx * bar_w
            by = sy(val)
            bh = max(0.0, (mt + ph) - by)
            color = PALETTE.get(key, "#3b82f6")
            el.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(2.0, bar_w-3):.1f}" height="{bh:.1f}" rx="3" fill="{color}"/>')
            if val > 0 and len(keys) <= 4:
                lbl = f"{val:.1f}" if val < 100 else f"{val:.0f}"
                el.append(f'<text x="{bx + (bar_w-3)/2:.1f}" y="{by-5:.1f}" text-anchor="middle" class="tick">{lbl}</text>')

    legend_y = mt + 12
    lx = ml + pw + 18
    for key in keys:
        color = PALETTE.get(key, "#3b82f6")
        el.append(f'<rect x="{lx}" y="{legend_y-9}" width="14" height="14" rx="3" fill="{color}"/>')
        el.append(f'<text x="{lx+22}" y="{legend_y+2}" class="legend">{html.escape(ALGO_LABELS.get(key, key))}</text>')
        legend_y += 24

    el.append("</svg>")
    out_path.write_text("\n".join(el), encoding="utf-8")


def generate_plots(csv_path: Path, out_dir: Path):
    rows = load_rows(csv_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated = []

    # 1. Thread Scaling Speedup
    scaling = [r for r in rows if r["experiment"] == "scaling"]
    if scaling:
        n_val = scaling[0]["matrix_size"]
        threads = sorted({r["threads"] for r in scaling})
        base_by_algo = {
            r["algorithm"]: r["median_ms"]
            for r in scaling
            if r["threads"] == 1
        }
        speedup_series = defaultdict(list)
        eff_series = defaultdict(list)
        ctx_series = defaultdict(list)

        for r in scaling:
            algo = r["algorithm"]
            t1 = base_by_algo.get(algo)
            if t1 and r["median_ms"] > 0:
                sp = t1 / r["median_ms"]
                speedup_series[algo].append((r["threads"], sp))
                eff_series[algo].append((r["threads"], (sp / r["threads"]) * 100.0))
            ctx_series[algo].append((r["threads"], r["vol_ctx"] + r["invol_ctx"]))

        ideal = [(t, min(float(t), 4.0)) for t in threads]
        p1 = out_dir / "01_thread_scaling_speedup.svg"
        write_line_chart_svg(
            p1,
            f"Thread Scaling Speedup (N = {n_val})",
            "Speedup S(T) = T_1 / T_p relative to each algorithm's 1-thread baseline on i7-6820HQ (4C/8T)",
            "Worker Thread Count (T)",
            "Speedup (x)",
            threads,
            speedup_series,
            vlines=[(4, "4 Physical Cores", "#0f766e"), (8, "8 Logical (HT)", "#b45309")],
            ideal_line=ideal,
        )
        generated.append(p1)

        p3 = out_dir / "03_parallel_efficiency.svg"
        write_line_chart_svg(
            p3,
            f"Parallel Efficiency vs. Thread Count (N = {n_val})",
            "Efficiency E(T) = S(T) / T * 100% — drops past 4 physical cores and degrades under oversubscription",
            "Worker Thread Count (T)",
            "Parallel Efficiency (%)",
            threads,
            eff_series,
            vlines=[(4, "4 Physical Cores", "#0f766e"), (8, "8 Logical (HT)", "#b45309")],
        )
        generated.append(p3)

        p3b = out_dir / "03b_os_context_switches.svg"
        write_line_chart_svg(
            p3b,
            f"OS Context Switches vs. Thread Count (N = {n_val})",
            "Average voluntary + involuntary context switches per trial measured via getrusage(RUSAGE_SELF)",
            "Worker Thread Count (T)",
            "Context Switches / Trial",
            threads,
            ctx_series,
            vlines=[(4, "4 Physical Cores", "#0f766e"), (8, "8 Logical (HT)", "#b45309")],
        )
        generated.append(p3b)

    # 2. GFLOPS vs Matrix Size
    size_rows = [r for r in rows if r["experiment"] == "matrix_size"]
    if size_rows:
        sizes = sorted({r["matrix_size"] for r in size_rows})
        gflops_by_algo = defaultdict(dict)
        for r in size_rows:
            gflops_by_algo[r["algorithm"]][f"{r['matrix_size']}"] = r["gflops"]

        p2 = out_dir / "02_gflops_vs_matrix_size.svg"
        write_grouped_bar_svg(
            p2,
            "Throughput Comparison Across Algorithms & Matrix Sizes",
            "Measured in GFLOPS (2 * N^3 / median_time) — sequential (T=1) vs parallel (T=4, physical affinity)",
            "Matrix Dimension (N x N)",
            "Throughput (GFLOPS)",
            [str(s) for s in sizes],
            gflops_by_algo,
        )
        generated.append(p2)

    # 4. Tile Size Sensitivity
    tile_rows = [r for r in rows if r["experiment"] == "tile_size"]
    if tile_rows:
        n_val = tile_rows[0]["matrix_size"]
        blocks = sorted({r["block_size"] for r in tile_rows})
        tile_series = {"pthread_tiled": [(r["block_size"], r["gflops"]) for r in tile_rows]}
        p4 = out_dir / "04_tile_size_sensitivity.svg"
        write_line_chart_svg(
            p4,
            f"Cache Tile Size Sensitivity (pthread_tiled, N = {n_val}, T = 4)",
            "32x32 tiles occupy 24 KB (3 x 8 KB) fitting inside i7-6820HQ's 32 KB per-core L1d cache",
            "Cache Block / Tile Size (B)",
            "Throughput (GFLOPS)",
            blocks,
            tile_series,
            vlines=[(32, "32 KB L1d Fit (B=32)", "#0f766e")],
        )
        generated.append(p4)

    # 5. CPU Affinity Comparison
    aff_rows = [r for r in rows if r["experiment"] == "affinity"]
    if aff_rows:
        n_val = aff_rows[0]["matrix_size"]
        threads = sorted({r["threads"] for r in aff_rows})
        aff_series = defaultdict(dict)
        for r in aff_rows:
            aff_series[r["affinity"]][f"T={r['threads']}"] = r["gflops"]
        p5 = out_dir / "05_cpu_affinity_comparison.svg"
        write_grouped_bar_svg(
            p5,
            f"CPU Affinity Policy Comparison (pthread_tiled, N = {n_val})",
            "Physical-first pinning vs Packed SMT siblings vs Linux CFS default scheduling",
            "Thread Count",
            "Throughput (GFLOPS)",
            [f"T={t}" for t in threads],
            aff_series,
        )
        generated.append(p5)

    # 6. Thread Pool vs Spawn-per-Run Overhead
    pool_rows = [r for r in rows if r["experiment"] == "pool_overhead"]
    if pool_rows:
        sizes = sorted({r["matrix_size"] for r in pool_rows})
        pool_series = defaultdict(dict)
        for r in pool_rows:
            pool_series[r["algorithm"]][f"N={r['matrix_size']}"] = r["median_ms"]
        p6 = out_dir / "06_thread_pool_vs_spawn.svg"
        write_grouped_bar_svg(
            p6,
            "Thread Creation Overhead: Spawn-per-Run vs. Persistent Thread Pool (T = 4)",
            "Median wall-clock time (ms, lower is better) across small-to-medium matrices",
            "Matrix Dimension",
            "Median Wall Time (ms)",
            [f"N={s}" for s in sizes],
            pool_series,
        )
        generated.append(p6)

    return generated


def main():
    parser = argparse.ArgumentParser(description="Plot OS matrix multiplication benchmark results.")
    parser.add_argument(
        "--input",
        default="results/benchmark.csv",
        help="Input benchmark CSV path (default: results/benchmark.csv)",
    )
    parser.add_argument(
        "--out-dir",
        default="results/plots",
        help="Output directory for generated charts (default: results/plots)",
    )
    args = parser.parse_args()

    csv_path = Path(args.input)
    if not csv_path.exists():
        raise SystemExit(f"Error: CSV file not found: {csv_path}\nRun scripts/run_benchmarks.sh first.")

    generated = generate_plots(csv_path, Path(args.out_dir))
    print(f"Generated {len(generated)} charts in {args.out_dir}:")
    for p in generated:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
