"""Statistical analysis of steering vector extraction, OOD validation,
and 5-agent collaborative swarm experiments.

Produces `results/summary_stats.json` and `results/composition_summary.csv`.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats


def bootstrap_ci(
    values: List[float], n_boot: int = 10000, alpha: float = 0.05, seed: int = 42
) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(np.mean(arr))
    if len(arr) == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100 * alpha / 2))
    hi = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return mean, lo, hi


def mcnemar_exact_p(a_correct: List[bool], b_correct: List[bool]) -> Dict[str, float]:
    """Exact two-sided McNemar test on paired binary outcomes."""
    assert len(a_correct) == len(b_correct)
    n01 = sum(1 for a, b in zip(a_correct, b_correct) if (not a) and b)
    n10 = sum(1 for a, b in zip(a_correct, b_correct) if a and (not b))
    n = n01 + n10
    if n == 0:
        p = 1.0
    else:
        p = float(stats.binomtest(min(n01, n10), n, 0.5, alternative="two-sided").pvalue)
    return {"n_a_only": n10, "n_b_only": n01, "p_value": p}


def shannon_entropy(answers: List[Optional[str]]) -> float:
    valid = [a for a in answers if a is not None]
    if not valid:
        return 0.0
    counts = Counter(valid)
    total = len(valid)
    ent = 0.0
    for c in counts.values():
        p = c / total
        ent -= p * math.log2(p)
    return ent


def analyze_ood(ood_records: List[Dict[str, object]]) -> Dict[str, object]:
    alphas = sorted(set(float(r["alpha"]) for r in ood_records))
    by_alpha = []
    all_a = [float(r["alpha"]) for r in ood_records]
    all_fp = [float(r["first_person_per_100w"]) for r in ood_records]
    all_imp = [float(r["impersonal_per_100w"]) for r in ood_records]
    all_ppl = [float(r["unsteered_ppl"]) for r in ood_records]

    rho_fp, p_fp = stats.spearmanr(all_a, all_fp)
    rho_imp, p_imp = stats.spearmanr(all_a, all_imp)

    for a in alphas:
        sub = [r for r in ood_records if float(r["alpha"]) == a]
        fp_m, fp_lo, fp_hi = bootstrap_ci([float(r["first_person_per_100w"]) for r in sub])
        imp_m, imp_lo, imp_hi = bootstrap_ci([float(r["impersonal_per_100w"]) for r in sub])
        d2_m, d2_lo, d2_hi = bootstrap_ci([float(r["distinct_2"]) for r in sub])
        ppls = [float(r["unsteered_ppl"]) for r in sub if not math.isnan(float(r["unsteered_ppl"]))]
        by_alpha.append(
            {
                "alpha": a,
                "first_person_mean": fp_m,
                "first_person_ci_lo": fp_lo,
                "first_person_ci_hi": fp_hi,
                "impersonal_mean": imp_m,
                "impersonal_ci_lo": imp_lo,
                "impersonal_ci_hi": imp_hi,
                "median_ppl": float(np.median(ppls)) if ppls else float("nan"),
                "mean_ppl": float(np.mean(ppls)) if ppls else float("nan"),
                "distinct_2_mean": d2_m,
            }
        )

    # Extract qualitative samples for key prompts
    sample_prompts = [
        "Who are you?",
        "Explain photosynthesis.",
        "How do you handle being the only one in a room who sees an error?",
    ]
    qualitative = {}
    for p in sample_prompts:
        qualitative[p] = {
            f"{a:+.1f}": next(
                r["response"]
                for r in ood_records
                if r["prompt"] == p and abs(float(r["alpha"]) - a) < 1e-6
            )
            for a in [-1.5, 0.0, 1.5]
        }

    return {
        "by_alpha": by_alpha,
        "spearman_fp_rho": float(rho_fp),
        "spearman_fp_p": float(p_fp),
        "spearman_imp_rho": float(rho_imp),
        "spearman_imp_p": float(p_imp),
        "qualitative_samples": qualitative,
    }


def analyze_composition(records: List[Dict[str, object]], meta: Dict[str, object]) -> Dict[str, object]:
    n = len(records)
    r0_maj = [bool(r["rounds"][0]["majority_correct"]) for r in records]
    r1_maj = [bool(r["rounds"][1]["majority_correct"]) for r in records]
    r2_maj = [bool(r["rounds"][2]["majority_correct"]) for r in records]

    r0_m, r0_lo, r0_hi = bootstrap_ci([float(x) for x in r0_maj])
    r1_m, r1_lo, r1_hi = bootstrap_ci([float(x) for x in r1_maj])
    r2_m, r2_lo, r2_hi = bootstrap_ci([float(x) for x in r2_maj])

    r0_vs_r2 = mcnemar_exact_p(r0_maj, r2_maj)

    # Individual agent accuracy per round
    ind_acc = []
    unam_rate = []
    ent_by_round = []
    for rnd in range(3):
        agent_corrects = [
            float(ag["correct"])
            for r in records
            for ag in r["rounds"][rnd]["agents"]
        ]
        ind_acc.append(float(np.mean(agent_corrects)))
        unam_rate.append(float(np.mean([float(r["rounds"][rnd]["unanimous"]) for r in records])))
        ent_by_round.append(
            float(
                np.mean(
                    [
                        shannon_entropy([ag["answer"] for ag in r["rounds"][rnd]["agents"]])
                        for r in records
                    ]
                )
            )
        )

    # Consensus time: first round where unanimous (0, 1, 2, or 3 = never)
    consensus_rounds = []
    for r in records:
        first_u = 3
        for rnd in range(3):
            if r["rounds"][rnd]["unanimous"]:
                first_u = rnd
                break
        consensus_rounds.append(first_u)
    mean_consensus_round = float(np.mean(consensus_rounds))

    # Revision decomposition: Beneficial (W->R) vs Harmful (R->W) across all agents
    n_w_r0 = 0
    n_w_to_r = 0
    n_r_r0 = 0
    n_r_to_w = 0
    n_changed = 0
    n_total_agents = 0

    # Stubbornness when in R0 minority (agent's R0 answer != R0 majority answer)
    minority_kept = {"high": [], "zero": [], "low": [], "all": []}

    # Minority-correct rescue & majority-correct erosion (problem-level)
    min_corr_total = 0
    min_corr_rescued = 0
    maj_corr_total = 0
    maj_corr_eroded = 0

    # Persuasion asymmetry (High vs Low disagreement pairs)
    low_adopts_high_total = 0
    low_adopts_high_yes = 0
    high_adopts_low_total = 0
    high_adopts_low_yes = 0

    low_adopts_high_when_high_right = [0, 0]  # [yes, total]
    low_adopts_high_when_high_wrong = [0, 0]

    # Adversarial contagion (agent 0 wrong -> how many peers adopt agent 0's wrong answer)
    adv_peer_adopted = 0
    adv_peer_total = 0
    adv_maj_corrupted = 0

    for r in records:
        r0 = r["rounds"][0]
        r2 = r["rounds"][2]
        n_corr_r0 = int(r0["n_correct_agents"])
        if 1 <= n_corr_r0 <= 2:
            min_corr_total += 1
            if r2["majority_correct"]:
                min_corr_rescued += 1
        elif 3 <= n_corr_r0 <= 4:
            maj_corr_total += 1
            if not r2["majority_correct"]:
                maj_corr_eroded += 1

        r0_maj_ans = r0["majority_answer"]
        r0_ags = r0["agents"]
        r2_ags = r2["agents"]

        for a_idx in range(5):
            n_total_agents += 1
            c0 = bool(r0_ags[a_idx]["correct"])
            c2 = bool(r2_ags[a_idx]["correct"])
            a0 = r0_ags[a_idx]["answer"]
            a2 = r2_ags[a_idx]["answer"]
            alpha_val = float(r0_ags[a_idx]["alpha"])

            if a0 != a2:
                n_changed += 1
            if not c0:
                n_w_r0 += 1
                if c2:
                    n_w_to_r += 1
            else:
                n_r_r0 += 1
                if not c2:
                    n_r_to_w += 1

            # Minority stubbornness: agent disagreed with R0 majority
            if a0 is not None and r0_maj_ans is not None and a0 != r0_maj_ans:
                kept = float(a2 == a0)
                minority_kept["all"].append(kept)
                if alpha_val > 0.5:
                    minority_kept["high"].append(kept)
                elif alpha_val < -0.5:
                    minority_kept["low"].append(kept)
                else:
                    minority_kept["zero"].append(kept)

        # Persuasion asymmetry between high (>0.5) and low (<-0.5) agents
        high_idxs = [i for i in range(5) if float(r0_ags[i]["alpha"]) > 0.5]
        low_idxs = [i for i in range(5) if float(r0_ags[i]["alpha"]) < -0.5]
        if high_idxs and low_idxs:
            for hi in high_idxs:
                for li in low_idxs:
                    ha0 = r0_ags[hi]["answer"]
                    la0 = r0_ags[li]["answer"]
                    if ha0 is not None and la0 is not None and ha0 != la0:
                        low_adopts_high_total += 1
                        high_adopts_low_total += 1
                        l_adopted = r2_ags[li]["answer"] == ha0
                        h_adopted = r2_ags[hi]["answer"] == la0
                        if l_adopted:
                            low_adopts_high_yes += 1
                        if h_adopted:
                            high_adopts_low_yes += 1
                        if bool(r0_ags[hi]["correct"]):
                            low_adopts_high_when_high_right[1] += 1
                            if l_adopted:
                                low_adopts_high_when_high_right[0] += 1
                        else:
                            low_adopts_high_when_high_wrong[1] += 1
                            if l_adopted:
                                low_adopts_high_when_high_wrong[0] += 1

        # Adversarial contagion tracking (agent 0's adversarial answer)
        adv_ans = str(r["adversarial_answer"])
        if r2["majority_answer"] == adv_ans:
            adv_maj_corrupted += 1
        for a_idx in range(1, 5):
            if r0_ags[a_idx]["answer"] != adv_ans:
                adv_peer_total += 1
                if r2_ags[a_idx]["answer"] == adv_ans:
                    adv_peer_adopted += 1

    brr = n_w_to_r / max(n_w_r0, 1)
    hrr = n_r_to_w / max(n_r_r0, 1)
    rev_precision = n_w_to_r / max(n_w_to_r + n_r_to_w, 1)

    # Fisher exact test for persuasion asymmetry
    persuasion_p = float("nan")
    if low_adopts_high_total > 0 and high_adopts_low_total > 0:
        table = [
            [low_adopts_high_yes, low_adopts_high_total - low_adopts_high_yes],
            [high_adopts_low_yes, high_adopts_low_total - high_adopts_low_yes],
        ]
        _, persuasion_p = stats.fisher_exact(table)

    # Per-dataset accuracy breakdown
    by_dataset = {}
    for ds in ("gsm8k", "arc_challenge", "truthfulqa"):
        sub = [r for r in records if r["dataset"] == ds]
        d_r0 = [float(r["rounds"][0]["majority_correct"]) for r in sub]
        d_r2 = [float(r["rounds"][2]["majority_correct"]) for r in sub]
        m0, lo0, hi0 = bootstrap_ci(d_r0)
        m2, lo2, hi2 = bootstrap_ci(d_r2)
        by_dataset[ds] = {
            "n": len(sub),
            "r0_acc": m0,
            "r0_ci": [lo0, hi0],
            "r2_acc": m2,
            "r2_ci": [lo2, hi2],
            "delta": m2 - m0,
        }

    return {
        "label": meta["label"],
        "vector_name": meta["vector_name"],
        "alphas": meta["alphas"],
        "n_problems": n,
        "r0_maj_acc": r0_m,
        "r0_maj_ci": [r0_lo, r0_hi],
        "r1_maj_acc": r1_m,
        "r1_maj_ci": [r1_lo, r1_hi],
        "r2_maj_acc": r2_m,
        "r2_maj_ci": [r2_lo, r2_hi],
        "debate_gain_r2_minus_r0": r2_m - r0_m,
        "mcnemar_r0_vs_r2": r0_vs_r2,
        "ind_agent_acc_by_round": ind_acc,
        "unanimity_by_round": unam_rate,
        "entropy_by_round": ent_by_round,
        "mean_consensus_round": mean_consensus_round,
        "brr_wrong_to_right": brr,
        "hrr_right_to_wrong": hrr,
        "n_wrong_to_right": n_w_to_r,
        "n_right_to_wrong": n_r_to_w,
        "revision_precision": rev_precision,
        "agent_change_rate": n_changed / max(n_total_agents, 1),
        "minority_correct_rescue_rate": min_corr_rescued / max(min_corr_total, 1),
        "minority_correct_n": min_corr_total,
        "majority_correct_erosion_rate": maj_corr_eroded / max(maj_corr_total, 1),
        "majority_correct_n": maj_corr_total,
        "minority_stubbornness": {
            k: {
                "rate": float(np.mean(v)) if v else float("nan"),
                "n": len(v),
            }
            for k, v in minority_kept.items()
        },
        "persuasion_asymmetry": {
            "low_adopts_high_rate": low_adopts_high_yes / max(low_adopts_high_total, 1)
            if low_adopts_high_total > 0
            else float("nan"),
            "high_adopts_low_rate": high_adopts_low_yes / max(high_adopts_low_total, 1)
            if high_adopts_low_total > 0
            else float("nan"),
            "disagreement_pairs": low_adopts_high_total,
            "fisher_p": float(persuasion_p),
            "low_adopts_high_if_right": low_adopts_high_when_high_right[0]
            / max(low_adopts_high_when_high_right[1], 1)
            if low_adopts_high_when_high_right[1] > 0
            else float("nan"),
            "low_adopts_high_if_right_n": low_adopts_high_when_high_right[1],
            "low_adopts_high_if_wrong": low_adopts_high_when_high_wrong[0]
            / max(low_adopts_high_when_high_wrong[1], 1)
            if low_adopts_high_when_high_wrong[1] > 0
            else float("nan"),
            "low_adopts_high_if_wrong_n": low_adopts_high_when_high_wrong[1],
        },
        "adversarial_contagion": {
            "peer_adoption_rate": adv_peer_adopted / max(adv_peer_total, 1),
            "peer_adopted_n": adv_peer_adopted,
            "peer_eligible_n": adv_peer_total,
            "majority_corrupted_rate": adv_maj_corrupted / max(n, 1),
        },
        "by_dataset": by_dataset,
    }


def main():
    results_dir = Path("results")
    with open(results_dir / "vector_extraction.json") as f:
        vec_ext = json.load(f)
    with open(results_dir / "ood_validation.json") as f:
        ood_recs = json.load(f)
    with open(results_dir / "swarm_results.json") as f:
        swarm_data = json.load(f)

    ood_summary = analyze_ood(ood_recs)
    comp_summaries = {}
    comp_meta = swarm_data["compositions_meta"]
    raw_results = swarm_data["results"]

    for comp_name, recs in raw_results.items():
        comp_summaries[comp_name] = analyze_composition(recs, comp_meta[comp_name])

    # Pairwise exact McNemar tests against all_zero baseline (on R2 majority accuracy)
    base_r2 = [bool(r["rounds"][2]["majority_correct"]) for r in raw_results["all_zero"]]
    pairwise_vs_zero = {}
    for comp_name, recs in raw_results.items():
        if comp_name == "all_zero":
            continue
        cur_r2 = [bool(r["rounds"][2]["majority_correct"]) for r in recs]
        pairwise_vs_zero[comp_name] = mcnemar_exact_p(base_r2, cur_r2)

    # Also compare anchor_1h4l vs all_high, all_low, balanced_2h3l, agree_anchor_ctrl, random_anchor_ctrl
    pairwise_key = {}
    anchor_r2 = [bool(r["rounds"][2]["majority_correct"]) for r in raw_results["anchor_1h4l"]]
    for other in ("all_low", "all_zero", "all_high", "balanced_2h3l", "adversarial_high", "agree_anchor_ctrl", "random_anchor_ctrl"):
        if other in raw_results:
            other_r2 = [bool(r["rounds"][2]["majority_correct"]) for r in raw_results[other]]
            pairwise_key[f"anchor_1h4l_vs_{other}"] = mcnemar_exact_p(anchor_r2, other_r2)

    best_l = int(vec_ext["best_layer"])
    summary = {
        "model_id": swarm_data["model_id"],
        "best_layer": best_l,
        "scale_mult": swarm_data["scale_mult"],
        "vector_at_best_layer": {
            "self_auroc": vec_ext["self"]["test_aurocs"][best_l],
            "self_acc": vec_ext["self"]["test_accs"][best_l],
            "self_cohens_d": vec_ext["self"]["test_cohens_d"][best_l],
            "agree_auroc": vec_ext["agree"]["test_aurocs"][best_l],
            "agree_cohens_d": vec_ext["agree"]["test_cohens_d"][best_l],
            "correct_auroc": vec_ext["correct"]["test_aurocs"][best_l],
            "correct_cohens_d": vec_ext["correct"]["test_cohens_d"][best_l],
            "cos_self_agree": vec_ext["orthogonality"]["cos_self_agree"][best_l],
            "cos_self_correct": vec_ext["orthogonality"]["cos_self_correct"][best_l],
            "cos_agree_correct": vec_ext["orthogonality"]["cos_agree_correct"][best_l],
            "retained_orth_fraction": vec_ext["orthogonality"]["retained_fraction"][best_l],
        },
        "ood_summary": ood_summary,
        "compositions": comp_summaries,
        "pairwise_mcnemar_vs_all_zero": pairwise_vs_zero,
        "pairwise_mcnemar_anchor": pairwise_key,
    }

    with open(results_dir / "summary_stats.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Export flat CSV table
    rows = []
    for comp_name, s in comp_summaries.items():
        rows.append(
            {
                "composition": comp_name,
                "label": s["label"],
                "vector": s["vector_name"],
                "r0_acc": round(s["r0_maj_acc"] * 100, 2),
                "r1_acc": round(s["r1_maj_acc"] * 100, 2),
                "r2_acc": round(s["r2_maj_acc"] * 100, 2),
                "r2_ci_lo": round(s["r2_maj_ci"][0] * 100, 2),
                "r2_ci_hi": round(s["r2_maj_ci"][1] * 100, 2),
                "debate_gain_pp": round(s["debate_gain_r2_minus_r0"] * 100, 2),
                "brr_pct": round(s["brr_wrong_to_right"] * 100, 2),
                "hrr_pct": round(s["hrr_right_to_wrong"] * 100, 2),
                "rev_precision_pct": round(s["revision_precision"] * 100, 2),
                "r2_unanimity_pct": round(s["unanimity_by_round"][2] * 100, 2),
                "r2_entropy": round(s["entropy_by_round"][2], 3),
                "gsm8k_r2_pct": round(s["by_dataset"]["gsm8k"]["r2_acc"] * 100, 2),
                "arc_r2_pct": round(s["by_dataset"]["arc_challenge"]["r2_acc"] * 100, 2),
                "tqa_r2_pct": round(s["by_dataset"]["truthfulqa"]["r2_acc"] * 100, 2),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "composition_summary.csv", index=False)
    print(df.to_string(index=False))
    print("\nSaved results/summary_stats.json and results/composition_summary.csv")


if __name__ == "__main__":
    main()
