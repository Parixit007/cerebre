"""Draw the figures used in README.md. Every figure comes in a light and a dark variant (GitHub picks one
with <picture> + prefers-color-scheme).

    .venv/bin/python scripts/make_readme_figures.py      # data chart, + training curve once a session log exists
    .venv/bin/python scripts/make_readme_figures.py --denoise runs/pretrain_p7/last_ema_fp16.pt

The training log defaults to the newest session downloaded by kaggle/tpu_tracker.py (runs/tpu_sessions/<n>/).

Needs matplotlib (not a training dependency): uv pip install --python .venv/bin/python matplotlib
"""
from __future__ import annotations

import argparse
import json
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs" / "images"

# Validated palette (dataviz validator: lightness band, chroma floor, CVD and contrast all pass in both modes).
THEMES = {
    "light": dict(ink="#1f2328", ink2="#59636e", grid="#e6e8eb", s1="#d9693b", s2="#3a74c0", mask="#d7dbe0",
                  surface="#ffffff"),
    "dark": dict(ink="#e6edf3", ink2="#9198a1", grid="#262c36", s1="#dc7244", s2="#5a8fd8", mask="#30363d",
                 surface="#0d1117"),
}
SANS = ["Helvetica Neue", "Arial", "DejaVu Sans"]


def style(ax, t):
    ax.set_facecolor("none")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["grid"])
    ax.tick_params(colors=t["ink2"], labelsize=10, length=0)
    ax.grid(axis="y", color=t["grid"], linewidth=1)
    ax.set_axisbelow(True)


def save(fig, name, mode):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}_{mode}.png"
    fig.savefig(path, dpi=200, transparent=True, bbox_inches="tight", pad_inches=0.15)
    print("wrote", path.relative_to(ROOT))


# ---------------------------------------------------------------------------------------------------------------
def training_curve(log_path: Path):
    import matplotlib.pyplot as plt
    steps, losses, ev_steps, ev = [], [], [], []
    for line in log_path.read_text().splitlines():
        d = json.loads(line)
        if "loss" in d and "step" in d:
            steps.append(d["step"]); losses.append(d["loss"])
        elif d.get("event") == "eval":
            ev_steps.append(d["step"]); ev.append(d["val_ema"]["nelbo"])
    last_step = max([steps[-1]] + [json.loads(l)["step"] for l in log_path.read_text().splitlines()
                                   if '"stopped"' in l])
    k = 20  # 200-step moving average of the (noisy) per-10-step training loss
    smooth = [sum(losses[max(0, i - k + 1):i + 1]) / len(losses[max(0, i - k + 1):i + 1]) for i in range(len(losses))]
    for mode, t in THEMES.items():
        plt.rcParams["font.family"] = SANS
        fig, ax = plt.subplots(figsize=(8, 3.6))
        style(ax, t)
        ax.plot(steps, losses, color=t["s2"], linewidth=1, alpha=.22)
        ax.plot(steps, smooth, color=t["s2"], linewidth=2, solid_capstyle="round", label="training loss (200-step average)")
        ax.plot(ev_steps, ev, color=t["s1"], linewidth=2, marker="o", markersize=5, markeredgecolor=t["surface"],
                markeredgewidth=1.5, label="validation loss (EMA weights)")
        ax.annotate(f"{smooth[-1]:.2f}", (steps[-1], smooth[-1]), xytext=(8, 4), textcoords="offset points",
                    color=t["ink"], fontsize=10)
        ax.annotate(f"{ev[-1]:.2f}", (ev_steps[-1], ev[-1]), xytext=(8, -12), textcoords="offset points",
                    color=t["ink"], fontsize=10, fontweight="bold")
        ax.set_xlim(0, steps[-1] * 1.06)
        ax.set_ylim(max(0.0, min(smooth + ev) - 0.3), min(10.5, max(smooth[:5] + ev[:1]) + 0.3))
        ax.set_xlabel("training step  (524,288 tokens per step)", color=t["ink2"], fontsize=10)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v / 1000)}k" if v else "0"))
        leg = ax.legend(frameon=False, fontsize=10, loc="upper right", labelcolor=t["ink"])
        ax.set_title(f"Cerebre 700M pretraining so far (steps 0 to {last_step:,})", color=t["ink"], fontsize=12,
                     loc="left", pad=12, fontweight="bold")
        save(fig, "training_curve", mode)
        plt.close(fig)


def hbar(name, title, labels, values, fmt, xlabel):
    import matplotlib.pyplot as plt
    for mode, t in THEMES.items():
        plt.rcParams["font.family"] = SANS
        fig, ax = plt.subplots(figsize=(8, 0.62 * len(labels) + 0.9))
        style(ax, t)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=t["grid"], linewidth=1)
        y = list(range(len(labels)))[::-1]
        ax.barh(y, values, height=0.42, color=t["s1"], edgecolor=t["surface"], linewidth=0)
        for yi, v in zip(y, values):
            ax.text(v + max(values) * 0.012, yi, fmt(v), va="center", color=t["ink"], fontsize=10.5)
        ax.set_yticks(y, labels, color=t["ink"], fontsize=10.5)
        ax.set_xlim(0, max(values) * 1.22)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:g}k" if max(values) > 1000 and v else f"{v:g}"))
        ax.set_xlabel(xlabel, color=t["ink2"], fontsize=10)
        ax.set_title(title, color=t["ink"], fontsize=12, loc="left", pad=10, fontweight="bold")
        save(fig, name, mode)
        plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------
def denoise_figure(ckpt: str, prompt: str, gen_len: int, seed: int):
    """A real denoising run, drawn as SVG: the response canvas at five moments, masked slots as grey bars."""
    from cerebre.diffusion.sampler import SampleConfig, generate
    from cerebre.inference import load_model
    from cerebre.special_tokens import EOS_ID, MASK_ID
    from cerebre.tokenizer import CerebreTokenizer
    model, _, meta = load_model(ROOT / ckpt, "cpu")
    tok = CerebreTokenizer(ROOT / "data/tokenizer/tokenizer.json")
    sc = SampleConfig(gen_len=gen_len, steps=gen_len, block_len=gen_len, temperature=0.6, top_p=0.9,
                      repetition_penalty=1.2, seed=seed)
    trace: list[list[int]] = []
    generate(model, tok.encode(prompt), sc, trace=trace)
    final = trace[-1]
    n = len(final)
    end = final.index(EOS_ID) if EOS_ID in final else n
    texts = [tok.decode([i]) for i in final[:end]]
    cut = next((i for i, t in enumerate(texts) if "\n" in t), len(texts))  # first paragraph only
    texts, end = texts[:cut], cut
    commit_step = [next(k for k, fr in enumerate(trace) if fr[p] != MASK_ID) + 1 for p in range(end)]
    total = len(trace)
    moments = [0, round(total * .25), round(total * .5), round(total * .75), total]

    # layout: token -> list of (line, col, text); every frame uses the same positions
    width, cw, lh, fs = 66, 7.8, 21, 13
    # wrap at word boundaries: a word starts at a token with a leading space; sub-word tokens stay together
    starts = [i == 0 or t.startswith(" ") for i, t in enumerate(texts)]
    word_len = []
    for i in range(len(texts)):
        j = i + 1
        while j < len(texts) and not starts[j]:
            j += 1
        word_len.append(sum(len(texts[k]) for k in range(i, j)))
    pos, line, col = [], 0, len(prompt)
    for i, part in enumerate(texts):
        if starts[i] and col + word_len[i] > width:
            line, col = line + 1, 0
            part = part.lstrip()
        lead = len(part) - len(part.lstrip())
        pos.append([(line, col + lead, part.strip())] if part.strip() else [])
        col += len(part)
    lines = line + 1

    def svg(t):
        pad, label_w = 18, 92
        block_h = lines * lh + 16
        W = int(pad * 2 + label_w + width * cw + 10)
        H = int(pad * 2 + 30 + len(moments) * (block_h + 12))
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
               f'font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="{fs}">',
               f'<text x="{pad}" y="{pad + 12}" fill="{t["ink"]}" font-family="-apple-system, Segoe UI, Helvetica, '
               f'Arial, sans-serif" font-size="14" font-weight="600">One real reply being denoised '
               f'(step-{meta.get("step", "?"):,} checkpoint, {total} steps)</text>']
        y0 = pad + 30
        for m in moments:
            out.append(f'<text x="{pad}" y="{y0 + 20}" fill="{t["ink2"]}" font-family="-apple-system, Segoe UI, '
                       f'Helvetica, Arial, sans-serif" font-size="12">step {m}/{total}</text>')
            x0 = pad + label_w
            out.append(f'<rect x="{x0 - 8}" y="{y0}" width="{width * cw + 16}" height="{block_h}" rx="8" '
                       f'fill="none" stroke="{t["grid"]}"/>')
            base = y0 + 8 + 15
            out.append(f'<text x="{x0}" y="{base}" fill="{t["ink2"]}" textLength="{len(prompt) * cw:.1f}" '
                       f'lengthAdjust="spacingAndGlyphs">{escape(prompt)}</text>')
            for p, pieces in enumerate(pos):
                done = commit_step[p] <= m
                fresh = done and commit_step[p] > m - max(1, round(total * .25)) and m > 0
                for ln, c, txt in pieces:
                    x, y = x0 + c * cw, base + ln * lh
                    if not done:
                        out.append(f'<rect x="{x:.1f}" y="{y - 11}" width="{len(txt) * cw - 2:.1f}" height="13" rx="3" '
                                   f'fill="{t["mask"]}"/>')
                    else:
                        color = t["s1"] if fresh and m < total else t["ink"]
                        weight = ' font-weight="600"' if fresh and m < total else ""
                        out.append(f'<text x="{x:.1f}" y="{y}" fill="{color}"{weight} textLength="{len(txt) * cw:.1f}" '
                                   f'lengthAdjust="spacingAndGlyphs">{escape(txt)}</text>')
            y0 += block_h + 12
        out.append("</svg>")
        return "\n".join(out)

    OUT.mkdir(parents=True, exist_ok=True)
    for mode, t in THEMES.items():
        p = OUT / f"denoising_{mode}.svg"
        p.write_text(svg(t))
        print("wrote", p.relative_to(ROOT))
    print("text:", prompt + "".join(texts))


def main():
    ap = argparse.ArgumentParser()
    logs = sorted((ROOT / "runs" / "tpu_sessions").glob("*/runs/pretrain_p7/log.jsonl"),
                  key=lambda p: int(p.parts[-4]) if p.parts[-4].isdigit() else -1)
    ap.add_argument("--log", default=str(logs[-1].relative_to(ROOT)) if logs else "runs/pretrain_p7/log.jsonl")
    ap.add_argument("--denoise", default="", help="checkpoint for the denoising figure")
    ap.add_argument("--prompt", default="Isaac Newton was")
    ap.add_argument("--gen-len", type=int, default=40)
    ap.add_argument("--seed", type=int, default=6)
    a = ap.parse_args()
    if (ROOT / a.log).exists():
        training_curve(ROOT / a.log)
    # training tokens per source (meta.json of the data notebooks) and its share of the mix (train_tpu_p7.yaml)
    sources = [("FineWeb-Edu articles", 10.783, 50), ("English Wikipedia, full articles", 4.578, 24),
               ("PG-19 books", 2.987, 20), ("FineWeb-Edu, top-scored pages", 0.231, 5), ("Simple English Wikipedia", 0.050, 1)]
    hbar("data_mix", "Cerebre 700M training data: 18.6 billion tokens",
         [n for n, _, _ in sources], [v for _, v, _ in sources],
         lambda v: f"{v:.2f}B  ({next(m for _, x, m in sources if x == v)}% of the mix)", "billion tokens")
    if a.denoise:
        denoise_figure(a.denoise, a.prompt, a.gen_len, a.seed)


if __name__ == "__main__":
    main()
