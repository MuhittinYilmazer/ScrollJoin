"""Build the Paris 4 aggregate chart without external dependencies."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE.parent / "results" / "flow_paris.json"
DEFAULT_OUTPUT = HERE / "flow.svg"


def count_at(total: dict, key: str) -> tuple[int, int]:
    item = total[key]
    return int(item["strict"]), int(item["n"])


def check_data(data: dict) -> dict:
    """Validate the compact aggregate fields used by the figure."""
    total = data["total"]
    depths = data["by_depth"]
    if len(depths) != 31:
        raise ValueError(f"expected 31 depths, found {len(depths)}")
    n_all = int(total["short"])
    depth_sum = sum(int(record["short"]) for record in depths.values())
    if depth_sum != n_all:
        raise ValueError(f"short-start total mismatch: depths sum to {depth_sum}, total is {n_all}")

    gate_hits, gate_n = count_at(total, "ribbon_reverse")
    ranked_hits, ranked_n = count_at(total, "flow_reverse")
    if gate_n != ranked_n:
        raise ValueError("selection comparison must use the same review count")

    original_hits, original_n = count_at(total, "original")
    ribbon_hits, ribbon_n = count_at(total, "ribbon")
    graph_hits, graph_n = count_at(total, "graph")
    flow_hits, flow_n = count_at(total, "flow")
    for name, n in (("original", original_n), ("ribbon", ribbon_n), ("flow", flow_n)):
        if n != n_all:
            raise ValueError(f"{name} geometry count must cover all {n_all} short starts, got {n}")
    if graph_n > n_all:
        raise ValueError("graph count exceeds the complete short-start set")

    ribbon_pairs = total["ribbon_pairs_all"]
    flow_pairs = total["flow_pairs_all"]
    flow_graph = total["flow_vs_graph"]
    graph_abstain = n_all - graph_n
    flow_graph_gains = int(flow_graph["gained"])
    shared_flow_graph_hits = int(flow_graph["shared"])
    flow_hits_on_graph_abstentions = flow_hits - flow_graph_gains - shared_flow_graph_hits
    graph_pair_gains = flow_graph_gains + flow_hits_on_graph_abstentions
    graph_pair_losses = int(flow_graph["lost"])
    if graph_pair_gains - graph_pair_losses != flow_hits - graph_hits:
        raise ValueError("Flow vs graph pair totals do not reconcile with strict-hit totals")
    if int(ribbon_pairs["gained"]) - int(ribbon_pairs["lost"]) != ribbon_hits - original_hits:
        raise ValueError("Ribbon paired gains and losses do not reconcile with the hit totals")
    if int(flow_pairs["gained"]) - int(flow_pairs["lost"]) != flow_hits - original_hits:
        raise ValueError("Flow paired gains and losses do not reconcile with the hit totals")

    return {
        "depths": len(depths),
        "n": n_all,
        "selection": (gate_hits, gate_n, ranked_hits, ranked_n),
        "geometry": [
            ("0.3 Ribbon", original_hits, original_n, "old"),
            ("Smooth Ribbon", ribbon_hits, ribbon_n, "ribbon"),
            ("Contour graph", graph_hits, n_all, "graph"),
            ("Flow", flow_hits, flow_n, "flow"),
        ],
        "graph_abstain": graph_abstain,
        "ribbon_pairs": (int(ribbon_pairs["gained"]), int(ribbon_pairs["lost"])),
        "flow_pairs": (int(flow_pairs["gained"]), int(flow_pairs["lost"])),
        "flow_graph_pairs": (graph_pair_gains, graph_pair_losses),
    }


def render_svg(summary: dict) -> str:
    width, height = 800, 656
    n_all = summary["n"]
    gate_hits, gate_n, ranked_hits, ranked_n = summary["selection"]
    original_hits = summary["geometry"][0][1]
    ribbon_hits = summary["geometry"][1][1]
    graph_hits = summary["geometry"][2][1]
    flow_hits = summary["geometry"][3][1]
    graph_abstain = summary["graph_abstain"]
    gain = ranked_hits - gate_hits
    gate_rate, ranked_rate = gate_hits / gate_n * 100, ranked_hits / ranked_n * 100

    def esc(value: object) -> str:
        return html.escape(str(value), quote=True)

    def label(x: int, y: int, value: object, size: int = 14, fill: str = "var(--fg)", weight: int = 400) -> str:
        return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}">{esc(value)}</text>'

    def rect(x: int, y: int, w: float, h: int, fill: str, rx: int = 5) -> str:
        return f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="{rx}" fill="{fill}"/>'

    pieces = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="chart-title chart-desc">',
        '<title id="chart-title">Corrected Ribbon and Flow at equal review counts</title>',
        f'<desc id="chart-desc">Across {summary["depths"]} PHercParis4 depths, Flow ranking finds {ranked_hits} strict hits in {ranked_n} review slots compared with {gate_hits} for corrected Ribbon by reverse error. On the same {n_all} short starts, the original walk has {original_hits} hits, smoothed Ribbon has {ribbon_hits}, the contour graph has {graph_hits} with {graph_abstain} abstentions counted as misses, and Flow has {flow_hits}. Paired gains and losses are shown below.</desc>',
        '<style>',
        ':root { color-scheme: light dark; --bg:#ffffff; --fg:#1f2328; --muted:#59636e; --line:#d0d7de; --track:#eaeef2; --card:#f6f8fa; --old:#6e7781; --ribbon:#8250df; --graph:#bf8700; --flow:#07847c; --select:#1f6feb; }',
        '@media (prefers-color-scheme: dark) { :root { --bg:#0d1117; --fg:#e6edf3; --muted:#9198a1; --line:#30363d; --track:#21262d; --card:#161b22; --old:#8b949e; --ribbon:#bc8cff; --graph:#e3b341; --flow:#39c5bb; --select:#58a6ff; } }',
        'text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }',
        '</style>',
        '<rect width="800" height="656" fill="var(--bg)"/>',
        label(40, 48, f"Strict path hits across {summary['depths']} depths", 25, weight=700),
        label(40, 75, "PHercParis4 · 1,024-voxel target · short starts only", 14, "var(--muted)"),
        '<rect x="32" y="96" width="736" height="151" rx="12" fill="var(--card)" stroke="var(--line)"/>',
        label(52, 122, f"REVERSE ERROR  ·  same {gate_n}-review budget", 12, "var(--muted)", 700),
        label(52, 145, f"{gate_hits} / {gate_n}", 15, "var(--old)", 700),
        rect(155, 134, 348, 12, "var(--track)", 6),
        rect(155, 134, 348 * gate_hits / gate_n, 12, "var(--old)", 6),
        label(52, 181, f"{ranked_hits} / {ranked_n}", 15, "var(--select)", 700),
        rect(155, 170, 348, 12, "var(--track)", 6),
        rect(155, 170, 348 * ranked_hits / ranked_n, 12, "var(--select)", 6),
        label(155, 205, "strict hits among reviewed starts", 12, "var(--muted)"),
        label(577, 159, f"{gain:+d}", 34, "var(--flow)", 750),
        label(578, 182, "strict hits", 13, "var(--muted)", 600),
        label(578, 203, f"{gate_rate:.0f}% → {ranked_rate:.0f}%", 14, "var(--fg)", 650),
        label(52, 229, "Corrected Ribbon → corrected Flow, each ranked by its own reverse error.", 12, "var(--muted)"),
        label(40, 280, f"GEOMETRY  ·  same {n_all} short starts", 16, weight=700),
        label(40, 301, "All methods share a denominator. Graph abstentions count as misses.", 12, "var(--muted)"),
        label(637, 301, "paired gains / losses", 10, "var(--muted)", 700),
        '<path d="M40 316H760" stroke="var(--line)"/>',
    ]

    colors = {"old": "var(--old)", "ribbon": "var(--ribbon)", "graph": "var(--graph)", "flow": "var(--flow)"}
    row_y = [346, 389, 432, 475]
    for (name, hits, denominator, key), y in zip(summary["geometry"], row_y):
        color = colors[key]
        bar_max = 351
        bar_width = bar_max * hits / denominator
        pieces.extend([
            label(40, y + 4, name, 14, "var(--fg)", 650 if key == "flow" else 500),
            rect(180, y - 8, bar_max, 14, "var(--track)", 7),
            rect(180, y - 8, bar_width, 14, color, 7),
            label(548, y + 4, f"{hits} / {denominator}", 14, "var(--fg)", 650),
        ])
    ribbon_gain, ribbon_loss = summary["ribbon_pairs"]
    flow_gain, flow_loss = summary["flow_pairs"]
    graph_gain, graph_loss = summary["flow_graph_pairs"]
    pieces.extend([
        label(637, 349, "baseline", 12, "var(--muted)"),
        label(637, 392, f"+{ribbon_gain} / −{ribbon_loss}", 12, "var(--ribbon)", 650),
        label(637, 435, "See below", 11, "var(--graph)", 650),
        label(637, 478, f"+{flow_gain} / −{flow_loss}", 12, "var(--flow)", 650),
        label(180, 507, f"Graph evaluated {n_all - graph_abstain} starts. Its {graph_abstain} abstentions count as misses.", 12, "var(--muted)"),
        '<rect x="32" y="531" width="736" height="89" rx="10" fill="var(--card)" stroke="var(--line)"/>',
        label(52, 556, "PAIRED OUTCOMES", 11, "var(--muted)", 700),
        label(52, 580, f"Against 0.3, smoothed Ribbon gained {ribbon_gain} and lost {ribbon_loss}. Flow gained {flow_gain} and lost {flow_loss}.", 13, "var(--fg)"),
        label(52, 602, f"Against the graph, Flow gained {graph_gain} and lost {graph_loss} including abstentions.", 13, "var(--fg)"),
        label(40, 644, "Strict hits require the full path to meet the locked branch, drift, coverage and endpoint thresholds.", 11, "var(--muted)"),
        '</svg>',
    ])
    return "\n".join(pieces) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="aggregate JSON, default ../results/flow_paris.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="output SVG, default docs/flow.svg")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    svg = render_svg(check_data(data))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(svg, encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
