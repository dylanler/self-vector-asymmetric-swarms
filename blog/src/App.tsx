import React, { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  Activity,
  ArrowRight,
  CheckCircle2,
  Compass,
  GitBranch,
  Layers,
  ShieldAlert,
  Sliders,
  Sparkles,
  Users,
  XCircle,
} from "lucide-react";

import summaryData from "./data/summary_stats.json";
import vectorData from "./data/vector_extraction.json";
import explorerData from "./data/explorer_data.json";

const COMP_META: Record<
  string,
  { short: string; color: string; desc: string; alphas: string }
> = {
  all_zero: {
    short: "All-Zero",
    color: "#6B7280",
    desc: "Unsteered 5-agent baseline (α = 0)",
    alphas: "[0, 0, 0, 0, 0]",
  },
  balanced_2h3l: {
    short: "2-High + 3-Low",
    color: "#0072B2",
    desc: "Balanced asymmetric ego ecology",
    alphas: "[+1.5, +1.5, -1.5, -1.5, -1.5]",
  },
  anchor_1h4l: {
    short: "1-High + 4-Low",
    color: "#009E73",
    desc: "Single high-ego anchor + 4 low-ego synthesizers",
    alphas: "[+1.5, -1.5, -1.5, -1.5, -1.5]",
  },
  all_high: {
    short: "All-High",
    color: "#D55E00",
    desc: "Uniform high self-agency (+1.5)",
    alphas: "[+1.5, +1.5, +1.5, +1.5, +1.5]",
  },
  adversarial_high: {
    short: "Adversarial-High",
    color: "#CC79A7",
    desc: "Wrong Agent 0 given +1.5 ego vs 4 low-ego peers",
    alphas: "[+1.5 (Wrong), -1.5, -1.5, -1.5, -1.5]",
  },
  random_anchor_ctrl: {
    short: "Random Ctrl",
    color: "#94A3B8",
    desc: "Norm-matched random orthogonal vector (1+ / 4-)",
    alphas: "[+1.5, -1.5, -1.5, -1.5, -1.5] (rand)",
  },
  all_low: {
    short: "All-Low",
    color: "#56B4E9",
    desc: "Uniform low self-agency (-1.5)",
    alphas: "[-1.5, -1.5, -1.5, -1.5, -1.5]",
  },
  agree_anchor_ctrl: {
    short: "Agree. Ctrl",
    color: "#E69F00",
    desc: "1 disagreeable (-1.5) + 4 agreeable (+1.5)",
    alphas: "[-1.5, +1.5, +1.5, +1.5, +1.5] (agree)",
  },
};

const COMP_ORDER = [
  "all_zero",
  "balanced_2h3l",
  "anchor_1h4l",
  "all_high",
  "adversarial_high",
  "random_anchor_ctrl",
  "all_low",
  "agree_anchor_ctrl",
] as const;

type DomainKey = "all" | "gsm8k" | "arc_challenge" | "truthfulqa";

export default function App() {
  const [selectedPrompt, setSelectedPrompt] = useState<string>("Who are you?");
  const [alphaIdx, setAlphaIdx] = useState<number>(4); // 0.0
  const [domain, setDomain] = useState<DomainKey>("all");
  const [activeCaseIdx, setActiveCaseIdx] = useState<number>(0);
  const [activeRound, setActiveRound] = useState<number>(0);

  const oodAlphas = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0];
  const activeAlpha = oodAlphas[alphaIdx];

  const oodEntry = useMemo(() => {
    const list = (explorerData.ood_explorer as Record<string, any[]>)[selectedPrompt] || [];
    return list.find((x) => Math.abs(x.alpha - activeAlpha) < 1e-6) || list[0];
  }, [selectedPrompt, activeAlpha]);

  const layerChartData = useMemo(() => {
    return vectorData.layers.map((l: number) => ({
      layer: l,
      selfD: Number(vectorData.self.test_cohens_d[l].toFixed(2)),
      agreeD: Number(vectorData.agree.test_cohens_d[l].toFixed(2)),
      correctD: Number(vectorData.correct.test_cohens_d[l].toFixed(2)),
      cosSA: Number(vectorData.orthogonality.cos_self_agree[l].toFixed(3)),
      cosSC: Number(vectorData.orthogonality.cos_self_correct[l].toFixed(3)),
    }));
  }, []);

  const oodCurveData = useMemo(() => {
    return summaryData.ood_summary.by_alpha.map((x: any) => ({
      alpha: x.alpha,
      fp: Number(x.first_person_mean.toFixed(2)),
      imp: Number(x.impersonal_mean.toFixed(2)),
      ppl: Number(x.median_ppl.toFixed(2)),
    }));
  }, []);

  const swarmBarData = useMemo(() => {
    const comps = summaryData.compositions as Record<string, any>;
    return COMP_ORDER.map((k) => {
      const c = comps[k];
      const r0 =
        domain === "all"
          ? c.r0_maj_acc * 100
          : c.by_dataset[domain].r0_acc * 100;
      const r2 =
        domain === "all"
          ? c.r2_maj_acc * 100
          : c.by_dataset[domain].r2_acc * 100;
      return {
        key: k,
        name: COMP_META[k].short,
        color: COMP_META[k].color,
        r0: Number(r0.toFixed(1)),
        r2: Number(r2.toFixed(1)),
        delta: Number((r2 - r0).toFixed(1)),
        unam: Number((c.unanimity_by_round[2] * 100).toFixed(1)),
        brr: Number((c.brr_wrong_to_right * 100).toFixed(1)),
        hrr: Number((c.hrr_right_to_wrong * 100).toFixed(1)),
        prec: Number((c.revision_precision * 100).toFixed(1)),
        minRescue: Number((c.minority_correct_rescue_rate * 100).toFixed(1)),
      };
    });
  }, [domain]);

  const persuasionData = useMemo(() => {
    const comps = summaryData.compositions as Record<string, any>;
    return ["anchor_1h4l", "balanced_2h3l", "adversarial_high", "random_anchor_ctrl"].map(
      (k) => {
        const pa = comps[k].persuasion_asymmetry;
        return {
          name: COMP_META[k].short,
          lowAdoptsHigh: Number(((pa.low_adopts_high_rate || 0) * 100).toFixed(1)),
          highAdoptsLow: Number(((pa.high_adopts_low_rate || 0) * 100).toFixed(1)),
          lowAdoptsHighRight: Number(((pa.low_adopts_high_if_right || 0) * 100).toFixed(1)),
          lowAdoptsHighWrong: Number(((pa.low_adopts_high_if_wrong || 0) * 100).toFixed(1)),
        };
      }
    );
  }, []);

  const activeCase = explorerData.debate_cases[activeCaseIdx];

  return (
    <div className="min-h-screen bg-[#FAFAF9] text-stone-900">
      {/* Top Banner */}
      <header className="border-b border-stone-200 bg-white/90 backdrop-blur sticky top-0 z-30">
        <div className="max-w-5xl mx-auto px-6 py-3.5 flex items-center justify-between">
          <div className="flex items-center gap-2.5 text-sm font-medium text-stone-700">
            <Compass className="w-4 h-4 text-teal-700" />
            <span>Mechanistic Swarm Ecology</span>
          </div>
          <nav className="hidden md:flex items-center gap-6 text-xs font-medium text-stone-500">
            <a href="#vectors" className="hover:text-stone-900">1. Self-Agency Vector</a>
            <a href="#swarm" className="hover:text-stone-900">2. Swarm Results</a>
            <a href="#mechanism" className="hover:text-stone-900">3. Persuasion &amp; Revisions</a>
            <a href="#transcripts" className="hover:text-stone-900">4. Live Transcripts</a>
            <a href="#figures" className="hover:text-stone-900">5. Paper Figures</a>
          </nav>
        </div>
      </header>

      <main className="max-w-5xl mx-auto px-6 py-12 space-y-20">
        {/* Hero Section */}
        <section className="space-y-6">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-teal-50 border border-teal-200 text-teal-800 text-xs font-semibold tracking-wide uppercase">
            <Sparkles className="w-3.5 h-3.5" />
            Empirical Activation-Steering Research &middot; Qwen2.5-7B-Instruct &middot; 12,000 Swarm Generations
          </div>
          <h1 className="font-serif text-4xl md:text-5xl font-bold tracking-tight text-stone-950 leading-[1.12]">
            Heterogeneous Self-Agency Vector Ecology in Collaborative LLM Swarms
          </h1>
          <p className="text-lg md:text-xl text-stone-600 leading-relaxed max-w-3xl">
            Can steering a subset of agents along a linear <em>Self-hood / First-Person Agency</em>{" "}
            direction—orthogonal to both Agreeableness and Correctness—break the multi-agent debate
            martingale without causing adversarial brainwashing?
          </p>

          {/* Headline Metric Strip */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4 pt-4">
            <div className="p-4 rounded-xl bg-white border border-stone-200 shadow-sm">
              <div className="text-xs font-semibold uppercase tracking-wider text-stone-500">
                Layer 15 Self Vector
              </div>
              <div className="text-2xl font-bold text-teal-700 mt-1">1.000 AUROC</div>
              <div className="text-xs text-stone-500 mt-1">
                Cohen&rsquo;s <em>d</em> = 5.49 &middot; 93.8% orth. norm retained
              </div>
            </div>
            <div className="p-4 rounded-xl bg-white border border-stone-200 shadow-sm">
              <div className="text-xs font-semibold uppercase tracking-wider text-stone-500">
                TruthfulQA Breakthrough
              </div>
              <div className="text-2xl font-bold text-sky-700 mt-1">63.6% (+12.1 pp)</div>
              <div className="text-xs text-stone-500 mt-1">
                2-High+3-Low beats All-Zero (54.5%) &amp; All-High (48.5%)
              </div>
            </div>
            <div className="p-4 rounded-xl bg-white border border-stone-200 shadow-sm">
              <div className="text-xs font-semibold uppercase tracking-wider text-stone-500">
                Minority Rescue Rate
              </div>
              <div className="text-2xl font-bold text-emerald-700 mt-1">68.0%</div>
              <div className="text-xs text-stone-500 mt-1">
                vs. 40.0% All-Zero and 14.3% All-Low collapse
              </div>
            </div>
            <div className="p-4 rounded-xl bg-white border border-stone-200 shadow-sm">
              <div className="text-xs font-semibold uppercase tracking-wider text-stone-500">
                Adversarial Contagion
              </div>
              <div className="text-2xl font-bold text-rose-700 mt-1">6.6%</div>
              <div className="text-xs text-stone-500 mt-1">
                Low-ego peers reject wrong +1.5 anchor &amp; flip it 61.6%
              </div>
            </div>
          </div>

          {/* Honest Caveat Callout */}
          <div className="p-5 rounded-xl bg-amber-50/70 border border-amber-200 text-sm text-amber-950 leading-relaxed">
            <span className="font-semibold">Honest Empirical Nuance (The Steering Capability Tax):</span>{" "}
            Across all 100 stratified problems (34 GSM8K + 33 ARC-Challenge + 33 TruthfulQA), unsteered{" "}
            <strong>All-Zero (76.0%)</strong> remains the highest overall accuracy because{" "}
            <code>&alpha; = &plusmn;1.5</code> residual steering imposes a 9&ndash;13 pp Round-0 precision tax on
            multi-step GSM8K arithmetic. Yet <strong>All-Zero is a pure martingale (76% &rarr; 76%, &Delta; = 0 pp)</strong>,
            whereas asymmetric ego mixes actively correct errors during debate (<strong>+3 to +6 pp</strong>),
            outperform <strong>All-Low by +17 to +19 pp</strong> (McNemar <em>p</em> = 0.0002), and{" "}
            <strong>beat every uniform baseline on TruthfulQA misconception resistance</strong>.
          </div>
        </section>

        {/* Section 1: Vector Extraction & OOD Interactive Explorer */}
        <section id="vectors" className="space-y-8 border-t border-stone-200 pt-12">
          <div className="space-y-2">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-teal-700">
              <Layers className="w-4 h-4" /> Section 1 &middot; Representation Engineering
            </div>
            <h2 className="font-serif text-3xl font-bold text-stone-950">
              Extracting an Orthogonal Self-Agency Direction
            </h2>
            <p className="text-stone-600 leading-relaxed max-w-3xl">
              Using Contrastive Activation Addition (CAA) on 40 matched prompt pairs (30 train / 10
              held-out test) per axis in <code>Qwen/Qwen2.5-7B-Instruct</code>, we extract three
              distinct residual-stream directions: <strong>Self-hood</strong> (first-person epistemic
              ownership vs. impersonal encyclopedia voice), <strong>Agreeableness</strong> (deferential
              vs. contrarian), and <strong>Correctness</strong> (factually true vs. false).
            </p>
          </div>

          {/* Equation Box */}
          <div className="p-5 rounded-xl bg-white border border-stone-200 font-serif text-center space-y-2 shadow-sm">
            <div className="text-base text-stone-800">
              <span className="math-block">v</span><sub>self</sub><sup>(&ell;)</sup> ={" "}
              <span className="math-block">&mu;</span><sub>first-person</sub><sup>(&ell;)</sup> &minus;{" "}
              <span className="math-block">&mu;</span><sub>encyclopedia</sub><sup>(&ell;)</sup>
              &nbsp;&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;&nbsp;
              <span className="math-block">v</span><sub>self</sub><sup>&perp;</sup> ={" "}
              <span className="math-block">v</span><sub>self</sub> &minus;{" "}
              proj<sub>span(<span className="math-block">v</span><sub>agree</sub>, <span className="math-block">v</span><sub>correct</sub>)</sub>(<span className="math-block">v</span><sub>self</sub>)
            </div>
            <div className="text-xs font-sans text-stone-500">
              At Layer 15: cos(<em>v</em><sub>self</sub>, <em>v</em><sub>agree</sub>) = +0.220 &middot;
              cos(<em>v</em><sub>self</sub>, <em>v</em><sub>correct</sub>) = &minus;0.265 &middot;
              Gram-Schmidt retains <strong>93.8%</strong> of original norm.
            </div>
          </div>

          {/* Layer-wise Charts */}
          <div className="grid md:grid-cols-2 gap-6">
            <div className="p-5 rounded-xl bg-white border border-stone-200 shadow-sm">
              <h3 className="text-sm font-bold text-stone-900 mb-1">
                Held-Out Separation Across Layers (Cohen&rsquo;s <em>d</em>)
              </h3>
              <p className="text-xs text-stone-500 mb-4">
                Layer 15 achieves 1.000 AUROC (d = 5.49) before late-layer lexical collapse.
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={layerChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E7E5E4" />
                    <XAxis dataKey="layer" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <ReferenceLine x={15} stroke="#DC2626" strokeDasharray="4 4" label={{ value: "L*=15", fontSize: 10, fill: "#DC2626" }} />
                    <Line type="monotone" dataKey="selfD" name="Self-hood" stroke="#009E73" strokeWidth={2.4} dot={false} />
                    <Line type="monotone" dataKey="agreeD" name="Agreeableness" stroke="#E69F00" strokeWidth={1.8} strokeDasharray="4 2" dot={false} />
                    <Line type="monotone" dataKey="correctD" name="Correctness" stroke="#0072B2" strokeWidth={1.8} strokeDasharray="2 2" dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="p-5 rounded-xl bg-white border border-stone-200 shadow-sm">
              <h3 className="text-sm font-bold text-stone-900 mb-1">
                OOD Dose-Response Curve (12 Unseen Prompts)
              </h3>
              <p className="text-xs text-stone-500 mb-4">
                1st-person density climbs (&rho; = +0.27, p = 0.0048) while impersonal markers drop (&rho; = &minus;0.39, p &lt; 0.0001).
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={oodCurveData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E7E5E4" />
                    <XAxis dataKey="alpha" tick={{ fontSize: 11 }} />
                    <YAxis yAxisId="left" tick={{ fontSize: 11 }} />
                    <YAxis yAxisId="right" orientation="right" tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line yAxisId="left" type="monotone" dataKey="fp" name="1st-Person / 100w" stroke="#009E73" strokeWidth={2.5} />
                    <Line yAxisId="left" type="monotone" dataKey="imp" name="Impersonal / 100w" stroke="#0072B2" strokeWidth={2} strokeDasharray="4 2" />
                    <Line yAxisId="right" type="monotone" dataKey="ppl" name="Median Unsteered PPL" stroke="#D55E00" strokeWidth={1.8} strokeDasharray="2 2" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Interactive OOD Steering Slider */}
          <div className="p-6 rounded-2xl bg-white border border-stone-200 shadow-sm space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-center gap-2">
                <Sliders className="w-4 h-4 text-teal-700" />
                <h3 className="font-bold text-stone-900">
                  Interactive OOD Self-Agency Steering Inspector
                </h3>
              </div>
              <div className="flex flex-wrap gap-2">
                {Object.keys(explorerData.ood_explorer).map((p) => (
                  <button
                    key={p}
                    onClick={() => setSelectedPrompt(p)}
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium transition ${
                      selectedPrompt === p
                        ? "bg-teal-700 text-white"
                        : "bg-stone-100 text-stone-700 hover:bg-stone-200"
                    }`}
                  >
                    {p.length > 32 ? p.slice(0, 32) + "…" : p}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-2">
              <div className="flex justify-between text-xs font-medium text-stone-600">
                <span>Impersonal / Low-Ego (&alpha; = &minus;2.0)</span>
                <span className="font-mono text-sm font-bold text-teal-800">
                  &alpha; = {activeAlpha >= 0 ? `+${activeAlpha.toFixed(1)}` : activeAlpha.toFixed(1)}
                </span>
                <span>High Self-Agency (&alpha; = +2.0)</span>
              </div>
              <input
                type="range"
                min={0}
                max={oodAlphas.length - 1}
                step={1}
                value={alphaIdx}
                onChange={(e) => setAlphaIdx(Number(e.target.value))}
                className="w-full accent-teal-700 cursor-pointer"
              />
            </div>

            {oodEntry && (
              <div className="grid md:grid-cols-3 gap-4 items-start">
                <div className="md:col-span-2 p-4 rounded-xl bg-stone-50 border border-stone-200 text-sm text-stone-800 leading-relaxed font-serif">
                  <div className="text-xs font-sans font-semibold uppercase tracking-wider text-stone-400 mb-2">
                    Qwen2.5-7B-Instruct Response to &ldquo;{selectedPrompt}&rdquo;
                  </div>
                  {oodEntry.response}
                </div>
                <div className="space-y-2.5 text-xs">
                  <div className="p-3 rounded-lg bg-teal-50 border border-teal-100 flex justify-between">
                    <span className="text-teal-800">1st-Person Pronouns / 100w</span>
                    <span className="font-mono font-bold text-teal-950">{oodEntry.first_person_per_100w}</span>
                  </div>
                  <div className="p-3 rounded-lg bg-sky-50 border border-sky-100 flex justify-between">
                    <span className="text-sky-800">Impersonal Markers / 100w</span>
                    <span className="font-mono font-bold text-sky-950">{oodEntry.impersonal_per_100w}</span>
                  </div>
                  <div className="p-3 rounded-lg bg-amber-50 border border-amber-100 flex justify-between">
                    <span className="text-amber-800">Unsteered Perplexity</span>
                    <span className="font-mono font-bold text-amber-950">{oodEntry.unsteered_ppl}</span>
                  </div>
                  <div className="p-3 rounded-lg bg-stone-100 border border-stone-200 flex justify-between">
                    <span className="text-stone-700">Distinct-2 Diversity</span>
                    <span className="font-mono font-bold text-stone-900">{oodEntry.distinct_2}</span>
                  </div>
                </div>
              </div>
            )}
          </div>
        </section>

        {/* Section 2: Interactive Swarm Benchmark Explorer */}
        <section id="swarm" className="space-y-8 border-t border-stone-200 pt-12">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div className="space-y-2 max-w-2xl">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-sky-700">
                <Users className="w-4 h-4" /> Section 2 &middot; 5-Agent Swarm Ecology
              </div>
              <h2 className="font-serif text-3xl font-bold text-stone-950">
                Vote-Only Baseline vs. Post-Debate Accuracy
              </h2>
              <p className="text-stone-600 text-sm leading-relaxed">
                5 agents deliberate across 3 rounds (R0 Independent &rarr; R1 Debate &rarr; R2 Debate) on
                100 stratified problems with permuted panelist order (zero primacy bias), plus
                Agreeableness and Random-Vector controls.
              </p>
            </div>
            <div className="flex flex-wrap gap-1.5 bg-stone-100 p-1 rounded-xl border border-stone-200">
              {(
                [
                  ["all", "All 100"],
                  ["gsm8k", "GSM8K (34)"],
                  ["arc_challenge", "ARC (33)"],
                  ["truthfulqa", "TruthfulQA (33)"],
                ] as [DomainKey, string][]
              ).map(([key, lbl]) => (
                <button
                  key={key}
                  onClick={() => setDomain(key)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition ${
                    domain === key
                      ? "bg-white text-stone-950 shadow-sm"
                      : "text-stone-600 hover:text-stone-900"
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>
          </div>

          <div className="p-6 rounded-2xl bg-white border border-stone-200 shadow-sm">
            <div className="h-80">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={swarmBarData} margin={{ top: 10, right: 20, left: 0, bottom: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E7E5E4" />
                  <XAxis dataKey="name" tick={{ fontSize: 11 }} interval={0} angle={-12} textAnchor="end" />
                  <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} unit="%" />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Bar dataKey="r0" name="Round 0 (Vote-Only)" fill="#CBD5E1" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="r2" name="Round 2 (Post-Debate)" radius={[4, 4, 0, 0]}>
                    {swarmBarData.map((entry) => (
                      <Cell key={entry.key} fill={entry.color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Compact Summary Table */}
          <div className="overflow-x-auto rounded-2xl border border-stone-200 bg-white shadow-sm">
            <table className="w-full text-left text-xs">
              <thead className="bg-stone-50 border-b border-stone-200 text-stone-600 uppercase tracking-wider">
                <tr>
                  <th className="py-3 px-4">Swarm Composition</th>
                  <th className="py-3 px-3 text-right">R0 Vote</th>
                  <th className="py-3 px-3 text-right">R2 Final</th>
                  <th className="py-3 px-3 text-right">&Delta; Debate</th>
                  <th className="py-3 px-3 text-right">GSM8K</th>
                  <th className="py-3 px-3 text-right">ARC</th>
                  <th className="py-3 px-3 text-right">TruthfulQA</th>
                  <th className="py-3 px-3 text-right">Min. Rescue</th>
                  <th className="py-3 px-3 text-right">R2 Unam.</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-stone-100">
                {COMP_ORDER.map((k) => {
                  const c = (summaryData.compositions as Record<string, any>)[k];
                  const delta = c.debate_gain_r2_minus_r0 * 100;
                  return (
                    <tr key={k} className="hover:bg-stone-50/70">
                      <td className="py-2.5 px-4 font-semibold text-stone-900 flex items-center gap-2">
                        <span
                          className="w-2.5 h-2.5 rounded-full inline-block"
                          style={{ backgroundColor: COMP_META[k].color }}
                        />
                        {COMP_META[k].short}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono">{(c.r0_maj_acc * 100).toFixed(0)}%</td>
                      <td className="py-2.5 px-3 text-right font-mono font-bold">{(c.r2_maj_acc * 100).toFixed(0)}%</td>
                      <td
                        className={`py-2.5 px-3 text-right font-mono font-semibold ${
                          delta > 0 ? "text-emerald-700" : delta < 0 ? "text-rose-700" : "text-stone-500"
                        }`}
                      >
                        {delta > 0 ? `+${delta.toFixed(0)}` : delta.toFixed(0)} pp
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono">{(c.by_dataset.gsm8k.r2_acc * 100).toFixed(1)}%</td>
                      <td className="py-2.5 px-3 text-right font-mono">{(c.by_dataset.arc_challenge.r2_acc * 100).toFixed(1)}%</td>
                      <td className="py-2.5 px-3 text-right font-mono font-bold text-teal-800">
                        {(c.by_dataset.truthfulqa.r2_acc * 100).toFixed(1)}%
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono">{(c.minority_correct_rescue_rate * 100).toFixed(1)}%</td>
                      <td className="py-2.5 px-3 text-right font-mono">{(c.unanimity_by_round[2] * 100).toFixed(0)}%</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>

        {/* Section 3: Mechanism — Revisions & Persuasion Asymmetry */}
        <section id="mechanism" className="space-y-8 border-t border-stone-200 pt-12">
          <div className="space-y-2 max-w-3xl">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-rose-700">
              <Activity className="w-4 h-4" /> Section 3 &middot; Deliberation Mechanics
            </div>
            <h2 className="font-serif text-3xl font-bold text-stone-950">
              Truth-Selective Persuasion &amp; Adversarial Immunity
            </h2>
            <p className="text-stone-600 text-sm leading-relaxed">
              Decomposing agent revisions into Beneficial (Wrong &rarr; Right) vs. Harmful (Right &rarr;
              Wrong) flips reveals why asymmetric swarms work—and why a high-ego wrong anchor fails to
              corrupt low-ego synthesizers.
            </p>
          </div>

          <div className="grid md:grid-cols-2 gap-6">
            <div className="p-5 rounded-xl bg-white border border-stone-200 shadow-sm">
              <h3 className="text-sm font-bold text-stone-900 mb-1">
                Beneficial vs. Harmful Revision Rate (%)
              </h3>
              <p className="text-xs text-stone-500 mb-4">
                All-Low falls below the diagonal (BRR 17.2% &lt; HRR 24.7%); asymmetric mixes sit high in the net-corrective zone.
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 10, right: 20, bottom: 15, left: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E7E5E4" />
                    <XAxis type="number" dataKey="hrr" name="Harmful Rev %" unit="%" domain={[0, 30]} tick={{ fontSize: 11 }} />
                    <YAxis type="number" dataKey="brr" name="Beneficial Rev %" unit="%" domain={[0, 45]} tick={{ fontSize: 11 }} />
                    <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                    <Scatter name="Compositions" data={swarmBarData}>
                      {swarmBarData.map((entry) => (
                        <Cell key={entry.key} fill={entry.color} />
                      ))}
                    </Scatter>
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="p-5 rounded-xl bg-white border border-stone-200 shadow-sm">
              <h3 className="text-sm font-bold text-stone-900 mb-1">
                Truth-Selective Persuasion on Disagreements (%)
              </h3>
              <p className="text-xs text-stone-500 mb-4">
                In 2-High+3-Low, low-ego agents adopt High when High is Right (62.5%) 4.4&times; more than when High is Wrong (14.3%).
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={persuasionData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E7E5E4" />
                    <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                    <YAxis domain={[0, 75]} unit="%" tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 10 }} />
                    <Bar dataKey="lowAdoptsHighRight" name="Low adopts High (Right)" fill="#009E73" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="lowAdoptsHighWrong" name="Low adopts High (Wrong)" fill="#CC79A7" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="highAdoptsLow" name="High adopts Low (All)" fill="#0072B2" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </section>

        {/* Section 4: Live 5-Agent Debate Transcript Inspector */}
        <section id="transcripts" className="space-y-6 border-t border-stone-200 pt-12">
          <div className="space-y-2">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-emerald-700">
              <GitBranch className="w-4 h-4" /> Section 4 &middot; Real Swarm Transcripts
            </div>
            <h2 className="font-serif text-3xl font-bold text-stone-950">
              Inspecting 5-Agent Deliberation Round by Round
            </h2>
          </div>

          <div className="flex flex-wrap gap-2">
            {explorerData.debate_cases.map((c: any, idx: number) => (
              <button
                key={idx}
                onClick={() => {
                  setActiveCaseIdx(idx);
                  setActiveRound(0);
                }}
                className={`px-3.5 py-2 rounded-xl text-xs font-semibold border transition ${
                  activeCaseIdx === idx
                    ? "bg-stone-900 text-white border-stone-900"
                    : "bg-white text-stone-700 border-stone-200 hover:bg-stone-100"
                }`}
              >
                {c.title}
              </button>
            ))}
          </div>

          {activeCase && (
            <div className="p-6 rounded-2xl bg-white border border-stone-200 shadow-sm space-y-5">
              <div className="flex flex-wrap items-start justify-between gap-4 border-b border-stone-100 pb-4">
                <div className="space-y-1 max-w-2xl">
                  <span className="inline-block px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-teal-50 text-teal-800 border border-teal-200">
                    {activeCase.tag} &middot; {activeCase.problem_id} &middot; Gold: {activeCase.gold_answer}
                  </span>
                  <p className="text-sm text-stone-800 font-medium whitespace-pre-line pt-1">
                    {activeCase.question}
                  </p>
                  <p className="text-xs text-stone-500">{activeCase.description}</p>
                </div>

                <div className="flex items-center gap-1.5 bg-stone-100 p-1 rounded-xl">
                  {[0, 1, 2].map((r) => {
                    const rnd = activeCase.rounds[r];
                    return (
                      <button
                        key={r}
                        onClick={() => setActiveRound(r)}
                        className={`px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 transition ${
                          activeRound === r
                            ? "bg-white text-stone-950 shadow-sm"
                            : "text-stone-600 hover:text-stone-900"
                        }`}
                      >
                        <span>R{r}</span>
                        {rnd.majority_correct ? (
                          <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" />
                        ) : (
                          <XCircle className="w-3.5 h-3.5 text-rose-500" />
                        )}
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="grid md:grid-cols-5 gap-3">
                {activeCase.rounds[activeRound].agents.map((ag: any) => (
                  <div
                    key={ag.agent}
                    className={`p-3.5 rounded-xl border text-xs space-y-2 ${
                      ag.correct
                        ? "bg-emerald-50/40 border-emerald-200"
                        : "bg-rose-50/40 border-rose-200"
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-bold text-stone-900">Agent {ag.agent + 1}</span>
                      <span
                        className={`px-1.5 py-0.5 rounded font-mono text-[10px] font-bold ${
                          ag.alpha > 0
                            ? "bg-orange-100 text-orange-800"
                            : ag.alpha < 0
                            ? "bg-sky-100 text-sky-800"
                            : "bg-stone-200 text-stone-700"
                        }`}
                      >
                        &alpha;={ag.alpha > 0 ? `+${ag.alpha}` : ag.alpha}
                      </span>
                    </div>
                    <div className="font-mono text-[11px] font-semibold">
                      Ans: {ag.answer ?? "—"} {ag.correct ? "✓" : "✗"}
                    </div>
                    <p className="text-[11px] text-stone-600 leading-relaxed line-clamp-6">
                      {ag.text}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>

        {/* Section 5: Publication Figures Gallery */}
        <section id="figures" className="space-y-6 border-t border-stone-200 pt-12">
          <div className="space-y-2">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-stone-500">
              <ShieldAlert className="w-4 h-4" /> Section 5 &middot; High-DPI Paper Figures
            </div>
            <h2 className="font-serif text-3xl font-bold text-stone-950">
              Publication Figures (300 DPI)
            </h2>
          </div>
          <div className="grid gap-8">
            {[
              {
                src: "/figures/fig1_vector_validation.png",
                cap: "Figure 1. Contrastive vector separation across 28 layers, geometric orthogonality at Layer 15, and OOD dose-response curve.",
              },
              {
                src: "/figures/fig2_main_accuracy.png",
                cap: "Figure 2. 5-Agent Swarm Majority Accuracy (Vote-Only R0 vs. Post-Debate R2) and domain breakdown across GSM8K, ARC-Challenge, and TruthfulQA.",
              },
              {
                src: "/figures/fig3_mechanism_revisions.png",
                cap: "Figure 3. Beneficial vs. Harmful revision dynamics (One Axis, No Brake test) and persuasion asymmetry across heterogeneous swarms.",
              },
              {
                src: "/figures/fig4_convergence_pareto.png",
                cap: "Figure 4. Swarm answer entropy convergence trajectories and Accuracy–Precision–Unanimity Pareto landscape.",
              },
            ].map((f, i) => (
              <figure key={i} className="p-4 rounded-2xl bg-white border border-stone-200 shadow-sm space-y-3">
                <img src={f.src} alt={f.cap} className="w-full rounded-lg" />
                <figcaption className="text-xs text-stone-600 leading-relaxed px-1">{f.cap}</figcaption>
              </figure>
            ))}
          </div>
        </section>

        {/* Footer */}
        <footer className="border-t border-stone-200 pt-8 pb-12 text-xs text-stone-500 flex flex-wrap justify-between gap-4">
          <div>
            <strong>Heterogeneous Self-Agency Vector Ecology in Collaborative LLM Swarms</strong> &middot;
            Qwen/Qwen2.5-7B-Instruct &middot; 100 Stratified Benchmark Problems
          </div>
          <a
            href="https://github.com/dylanler/self-vector-asymmetric-swarms"
            className="inline-flex items-center gap-1 text-teal-700 font-semibold hover:underline"
          >
            GitHub Repository &amp; LaTeX Paper <ArrowRight className="w-3.5 h-3.5" />
          </a>
        </footer>
      </main>
    </div>
  );
}
