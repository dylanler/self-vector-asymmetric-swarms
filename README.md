# Heterogeneous Self-Agency Vector Ecology in Collaborative LLM Swarms

**Research Question:** Extracting an orthogonal *Self-hood / First-Person Agency* steering vector ($v_{\text{self}}^{\perp}$, distinct from Agreeableness and Correctness) in `Qwen/Qwen2.5-7B-Instruct` and sweeping heterogeneous ego mixtures across 5-agent collaborative reasoning swarms ($N=100$ stratified problems from GSM8K, ARC-Challenge, and TruthfulQA; 8 compositions; 12,000 generations): does an asymmetric ego ecology outperform uniform swarms on collaborative reasoning, error correction, and adversarial robustness?

- **Paper:** [`paper/main.pdf`](paper/main.pdf) (6 pages, compiled from [`paper/main.tex`](paper/main.tex))
- **Interactive Research Blog:** [`blog/`](blog/) (Vercel-ready Vite + React + Tailwind + Recharts; deploy with root directory `blog/` or root `vercel.json`)
- **Raw Data & Statistics:** [`results/`](results/) (`summary_stats.json`, `composition_summary.csv`, `vector_extraction.json`, `ood_validation.json`, `swarm_results.json`)

---

## Headline Empirical Findings

1. **Orthogonal Self-Agency Extraction (Layer 15):** $v_{\text{self}}$ achieves **1.000 held-out AUROC** (Cohen's $d = 5.49$), remains nearly orthogonal to Agreeableness ($\cos = +0.220$) and Correctness ($\cos = -0.265$; **93.8%** norm retained after Gram–Schmidt orthogonalization), and monotonically modulates first-person agency on 12 OOD prompts (Spearman $\rho = +0.270, p = 0.0048$; impersonal markers $\rho = -0.386, p = 3.6 \times 10^{-5}$; $\text{distinct-2} \ge 0.965$).
2. **Uniform Low-Ego Collapses; Asymmetric Mixes Break the Debate Martingale:** `All-Low (-1.5)` collapses during deliberation (**63% → 52%**, $\Delta = -11\text{ pp}$, McNemar $p = 0.013$), whereas asymmetric ecologies (`2-High + 3-Low`: **71%**, $+6\text{ pp}$; `1-High + 4-Low`: **69%**, $+3\text{ pp}$) decisively outperform `All-Low` ($p = 0.0002$), `Random-Vector Control` (**61%**), and `Agreeableness Control` (**32%**), rescuing up to **68.0%** of minority-correct problems (vs. 40.0% for `All-Zero` and 14.3% for `All-Low`).
3. **TruthfulQA Misconception Breakthrough vs. GSM8K Steering Tax:** On TruthfulQA ($n=33$), *both* asymmetric mixes beat every uniform swarm—including unsteered `All-Zero` (**63.6%** and **60.6%** vs. **54.5%** `All-Zero`, **48.5%** `All-High`, **45.5%** `All-Low`). Across all 100 problems, unsteered `All-Zero` remains highest overall (**76.0%**, $\Delta = 0\text{ pp}$ pure martingale) because $\alpha = \pm 1.5$ steering imposes a 9–13 pp Round-0 arithmetic precision tax on GSM8K.
4. **Truth-Selective Persuasion & Adversarial Immunity:** Low-ego synthesizers adopt a high-ego peer's answer **62.5%** of the time when the high-ego peer is *right* vs. only **14.3%** when it is *wrong* (`2-High + 3-Low`). Under `Adversarial-High` (wrong Agent 0 steered to $+1.5$), peer contagion is only **6.6%**, while the wrong anchor itself converts to the low-ego peers **61.6%** of the time (Fisher $p < 10^{-4}$), driving group accuracy up **57% → 65% (+8 pp)**.

---

## Summary Results Table ($N = 100$ Stratified Problems)

| Swarm Composition | R0 Vote | R2 Final [95% CI] | $\Delta$ Debate | GSM8K (34) | ARC (33) | TruthfulQA (33) | BRR (W→R) | HRR (R→W) | Min. Rescue | R2 Unam. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All-Zero (Baseline)** | 76.0% | **76.0%** [67, 84] | 0.0 pp | **79.4%** | **93.9%** | 54.5% | 32.9% | **7.6%** | 40.0% | 78.0% |
| **2-High + 3-Low (Balanced)** | 65.0% | 71.0% [62, 80] | +6.0 pp | 64.7% | 84.8% | **63.6%** | 36.4% | 17.5% | **68.0%** | 47.0% |
| **1-High + 4-Low (Anchor)** | 66.0% | 69.0% [60, 78] | +3.0 pp | 58.8% | 87.9% | 60.6% | 36.0% | 16.7% | 52.0% | 47.0% |
| **All-High (+1.5)** | 67.0% | 69.0% [60, 78] | +2.0 pp | 67.6% | 90.9% | 48.5% | 29.8% | 16.2% | 40.0% | 66.0% |
| **Adversarial-High (Wrong +1.5)** | 57.0% | 65.0% [56, 74] | **+8.0 pp** | 58.8% | 87.9% | 48.5% | **40.7%** | 18.7% | 39.1% | 49.0% |
| **Random Control (1+ / 4-)** | 60.0% | 61.0% [52, 70] | +1.0 pp | 47.1% | 90.9% | 45.5% | 21.9% | 11.9% | 38.5% | 58.0% |
| **All-Low (-1.5)** | 63.0% | 52.0% [42, 62] | -11.0 pp* | 32.4% | 78.8% | 45.5% | 17.2% | 24.7% | 14.3% | 51.0% |
| **Agree. Control (1-Dis + 4-Agr)** | 32.0% | 32.0% [23, 41] | 0.0 pp | 2.9% | 78.8% | 15.2% | 4.2% | 15.7% | 15.4% | 6.0% |

*\*McNemar exact $p = 0.013$ for Round 0 → Round 2 collapse in All-Low.*

---

## Key Figures

![Vector Extraction, Orthogonality, and OOD Validation](figures/fig1_vector_validation.png)
![Main Swarm Accuracy and Domain Breakdown](figures/fig2_main_accuracy.png)
![Deliberation Mechanics: Revisions and Persuasion Asymmetry](figures/fig3_mechanism_revisions.png)
![Consensus Speed and Pareto Landscape](figures/fig4_convergence_pareto.png)

---

## Reproduction

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run ephemeral Modal GPU experiment (extract vectors + 100-problem 8-composition swarm)
modal run modal_run.py --stage all --scale-mult 1.6 --batch-size 125

# 3. Compute statistics and regenerate 300 DPI figures
python3 src/analyze.py
python3 src/plot_figures.py

# 4. Build interactive research blog
cd blog && npm install && npm run build

# 5. Compile LaTeX paper
cd ../paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
