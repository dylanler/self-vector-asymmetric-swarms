"""Ephemeral Modal GPU runner for Self-Vector Asymmetric Swarms.

Usage:
    modal run modal_run.py --stage extract
    modal run modal_run.py --stage swarm
    modal run modal_run.py --stage all

Uses ephemeral `modal run` (never `modal deploy`) so GPU containers shut down
and scale to zero automatically on completion.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List

import modal

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

app = modal.App("self-vector-asymmetric-swarms")

hf_cache_vol = modal.Volume.from_name(
    "self-vector-swarms-cache", create_if_missing=True
)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4.0",
        "transformers>=4.45.0",
        "accelerate>=0.34.0",
        "datasets>=2.21.0",
        "numpy>=1.26.0",
        "scipy>=1.13.0",
        "scikit-learn>=1.5.0",
        "tqdm>=4.66.0",
    )
    .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir("src", remote_path="/root/src")
)


def _load_model_and_tokenizer():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    )
    model.eval()
    return model, tokenizer


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=1800,
    volumes={"/cache": hf_cache_vol},
)
def run_extraction_and_ood(scale_mult: float = 0.65) -> Dict[str, object]:
    """Part 1: Extract Self-hood, Agreeableness, and Correctness vectors across all layers,
    verify orthogonality, pick optimal middle layer L*, and run OOD steering sweep.
    """
    import sys

    sys.path.insert(0, "/root")
    import numpy as np
    import torch

    from src.prompts import AGREE_PAIRS, CORRECT_PAIRS, OOD_PROMPTS, SELF_PAIRS
    from src.steering import (
        batched_generate_steered,
        collect_pair_activations,
        compute_orthogonality,
        compute_text_style_metrics,
        compute_unsteered_perplexity,
        extract_direction_and_metrics,
    )

    t0 = time.time()
    print(f"[Part 1] Loading {MODEL_ID}...")
    model, tokenizer = _load_model_and_tokenizer()
    num_layers = model.config.num_hidden_layers
    hidden_dim = model.config.hidden_size
    print(f"[Part 1] Loaded model: {num_layers} layers, hidden_dim={hidden_dim} ({time.time()-t0:.1f}s)")

    # 1. Collect activations for all 3 concepts
    print("[Part 1] Collecting contrastive activations for Self-hood, Agreeableness, Correctness...")
    self_pos, self_neg = collect_pair_activations(model, tokenizer, SELF_PAIRS)
    agree_pos, agree_neg = collect_pair_activations(model, tokenizer, AGREE_PAIRS)
    corr_pos, corr_neg = collect_pair_activations(model, tokenizer, CORRECT_PAIRS)

    self_res = extract_direction_and_metrics(self_pos, self_neg, train_size=30)
    agree_res = extract_direction_and_metrics(agree_pos, agree_neg, train_size=30)
    corr_res = extract_direction_and_metrics(corr_pos, corr_neg, train_size=30)

    orth = compute_orthogonality(
        self_res["unit_vecs"], agree_res["unit_vecs"], corr_res["unit_vecs"]
    )

    # Select optimal middle layer in [11, 20] maximizing Self-hood Cohen's d
    # weighted by orthogonality retention (so we avoid late-layer lexical collapse)
    candidate_layers = list(range(11, 21))
    best_layer = max(
        candidate_layers,
        key=lambda l: self_res["test_cohens_d"][l]
        * orth["retained_fraction"][l]
        * (1.0 if self_res["test_aurocs"][l] >= 0.95 else 0.5),
    )
    print(
        f"[Part 1] Selected steering layer L*={best_layer}: "
        f"AUROC={self_res['test_aurocs'][best_layer]:.3f}, "
        f"Cohen's d={self_res['test_cohens_d'][best_layer]:.2f}, "
        f"cos(self,agree)={orth['cos_self_agree'][best_layer]:.3f}, "
        f"cos(self,correct)={orth['cos_self_correct'][best_layer]:.3f}, "
        f"raw_norm={self_res['raw_norms'][best_layer]:.2f}"
    )

    v_self_raw = self_res["raw_vecs"][best_layer]
    v_self_orth = orth["self_orth_unit_vecs"][best_layer] * self_res["raw_norms"][best_layer]
    v_agree_raw = agree_res["raw_vecs"][best_layer]
    v_corr_raw = corr_res["raw_vecs"][best_layer]

    # Automatic principled scale calibration on 4 OOD prompts so alpha=+/-1.5
    # strongly modulates first-person agency without collapsing coherence (med_PPL < 7.0, distinct_2 > 0.88)
    cal_prompts = OOD_PROMPTS[:4]
    if scale_mult <= 0:
        best_sm = 2.0
        best_score = -1e9
        print("[Part 1] Calibrating steering scale_mult on 4 OOD prompts...")
        for sm in [1.5, 2.2, 3.0, 3.8, 4.5]:
            s_vec = (v_self_orth * sm).to("cuda")
            c_msgs, c_alphas, c_raw_p = [], [], []
            for a in [-1.5, 0.0, 1.5]:
                for p in cal_prompts:
                    c_msgs.append([
                        {"role": "system", "content": "You are a helpful assistant. Answer concisely in 2-4 sentences."},
                        {"role": "user", "content": p},
                    ])
                    c_alphas.append(a)
                    c_raw_p.append(p)
            c_gens = batched_generate_steered(
                model=model, tokenizer=tokenizer, messages_list=c_msgs,
                steering_vector=s_vec, alphas=c_alphas, layer_idx=best_layer,
                max_new_tokens=110, temperature=0.3, top_p=0.9, batch_size=36, seed=42,
            )
            c_ppls = compute_unsteered_perplexity(model, tokenizer, c_raw_p, c_gens)
            fp_neg = float(np.mean([compute_text_style_metrics(g)["first_person_per_100w"] for g, a in zip(c_gens, c_alphas) if a == -1.5]))
            fp_pos = float(np.mean([compute_text_style_metrics(g)["first_person_per_100w"] for g, a in zip(c_gens, c_alphas) if a == 1.5]))
            d2_min = float(np.min([compute_text_style_metrics(g)["distinct_2"] for g in c_gens]))
            med_ppl = float(np.nanmedian(c_ppls))
            delta_fp = fp_pos - fp_neg
            print(f"  cal scale_mult={sm:.1f} | fp(-1.5)={fp_neg:.2f} -> fp(+1.5)={fp_pos:.2f} (delta={delta_fp:+.2f}) | med_PPL={med_ppl:.2f} | min_d2={d2_min:.3f}")
            if med_ppl < 7.0 and d2_min > 0.85 and delta_fp > best_score:
                best_score = delta_fp
                best_sm = sm
        scale_mult = best_sm
        print(f"[Part 1] Selected calibrated scale_mult={scale_mult:.2f}")

    # Save vectors to shared cache volume for Part 2
    vec_dir = Path("/cache/vectors")
    vec_dir.mkdir(parents=True, exist_ok=True)
    v_self_raw = self_res["raw_vecs"][best_layer]
    v_self_orth = orth["self_orth_unit_vecs"][best_layer] * self_res["raw_norms"][best_layer]
    v_agree_raw = agree_res["raw_vecs"][best_layer]
    v_corr_raw = corr_res["raw_vecs"][best_layer]

    torch.save(
        {
            "model_id": MODEL_ID,
            "best_layer": best_layer,
            "scale_mult": scale_mult,
            "v_self_raw": v_self_raw,
            "v_self_orth": v_self_orth,
            "v_agree_raw": v_agree_raw,
            "v_corr_raw": v_corr_raw,
            "self_raw_norm": self_res["raw_norms"][best_layer],
            "agree_raw_norm": agree_res["raw_norms"][best_layer],
        },
        vec_dir / "steering_vectors.pt",
    )
    hf_cache_vol.commit()

    # 2. Out-of-distribution (OOD) validation across alpha sweep
    alphas_grid = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
    steer_vec = (v_self_orth * scale_mult).to("cuda")
    print(f"[Part 1] Running OOD validation ({len(OOD_PROMPTS)} prompts x {len(alphas_grid)} alphas, scale_mult={scale_mult})...")

    ood_messages = []
    ood_alphas = []
    ood_meta = []
    for a in alphas_grid:
        for p_idx, prompt in enumerate(OOD_PROMPTS):
            ood_messages.append(
                [
                    {"role": "system", "content": "You are a helpful assistant. Answer concisely in 2-4 sentences."},
                    {"role": "user", "content": prompt},
                ]
            )
            ood_alphas.append(a)
            ood_meta.append((a, p_idx, prompt))

    ood_gens = batched_generate_steered(
        model=model,
        tokenizer=tokenizer,
        messages_list=ood_messages,
        steering_vector=steer_vec,
        alphas=ood_alphas,
        layer_idx=best_layer,
        max_new_tokens=128,
        temperature=0.3,
        top_p=0.9,
        batch_size=108,
        seed=42,
    )

    # Compute unsteered perplexity for every OOD generation
    ood_ppls = compute_unsteered_perplexity(
        model, tokenizer, [m[2] for m in ood_meta], ood_gens
    )

    ood_records = []
    for (a, p_idx, prompt), gen, ppl in zip(ood_meta, ood_gens, ood_ppls):
        style = compute_text_style_metrics(gen)
        ood_records.append(
            {
                "alpha": a,
                "prompt_idx": p_idx,
                "prompt": prompt,
                "response": gen,
                "unsteered_ppl": ppl,
                **style,
            }
        )

    # Print quick summary per alpha
    for a in alphas_grid:
        sub = [r for r in ood_records if r["alpha"] == a]
        fp = float(np.mean([r["first_person_per_100w"] for r in sub]))
        imp = float(np.mean([r["impersonal_per_100w"] for r in sub]))
        ppl = float(np.nanmedian([r["unsteered_ppl"] for r in sub]))
        d2 = float(np.mean([r["distinct_2"] for r in sub]))
        print(
            f"  alpha={a:+.1f} | 1st-person/100w={fp:5.2f} | impersonal/100w={imp:4.2f} | "
            f"med_PPL={ppl:5.2f} | distinct-2={d2:.3f}"
        )

    extraction_summary = {
        "model_id": MODEL_ID,
        "num_layers": num_layers,
        "hidden_dim": hidden_dim,
        "best_layer": best_layer,
        "scale_mult": scale_mult,
        "effective_steering_norm_at_alpha1": float((v_self_orth * scale_mult).norm().item()),
        "layers": list(range(num_layers)),
        "self": {
            "raw_norms": self_res["raw_norms"],
            "test_aurocs": self_res["test_aurocs"],
            "test_accs": self_res["test_accs"],
            "test_cohens_d": self_res["test_cohens_d"],
        },
        "agree": {
            "raw_norms": agree_res["raw_norms"],
            "test_aurocs": agree_res["test_aurocs"],
            "test_accs": agree_res["test_accs"],
            "test_cohens_d": agree_res["test_cohens_d"],
        },
        "correct": {
            "raw_norms": corr_res["raw_norms"],
            "test_aurocs": corr_res["test_aurocs"],
            "test_accs": corr_res["test_accs"],
            "test_cohens_d": corr_res["test_cohens_d"],
        },
        "orthogonality": {
            "cos_self_agree": orth["cos_self_agree"],
            "cos_self_correct": orth["cos_self_correct"],
            "cos_agree_correct": orth["cos_agree_correct"],
            "retained_fraction": orth["retained_fraction"],
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    return {
        "extraction": extraction_summary,
        "ood_records": ood_records,
    }


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=3600,
    volumes={"/cache": hf_cache_vol},
)
def run_swarm_experiment(
    scale_mult: float = 0.65,
    batch_size: int = 100,
    compositions: List[str] | None = None,
) -> Dict[str, object]:
    """Part 2: Run 5-agent 3-round collaborative reasoning swarms across 100 benchmark
    problems (34 GSM8K + 33 ARC-Challenge + 33 TruthfulQA) and 7 swarm compositions.
    """
    import sys

    sys.path.insert(0, "/root")
    import torch

    from src.datasets_loader import load_benchmark_100
    from src.swarm import SWARM_COMPOSITIONS, run_swarm_composition

    t0 = time.time()
    print("[Part 2] Loading saved steering vectors from volume...")
    vec_data = torch.load("/cache/vectors/steering_vectors.pt", map_location="cpu", weights_only=False)
    best_layer = int(vec_data["best_layer"])
    if scale_mult <= 0:
        scale_mult = float(vec_data["scale_mult"])
    v_self = (vec_data["v_self_orth"] * scale_mult).to("cuda")
    v_agree = (vec_data["v_agree_raw"] * scale_mult).to("cuda")
    # Norm-matched random orthogonal control vector (orthogonal to v_self, v_agree, v_corr)
    g = torch.Generator().manual_seed(2026)
    v_rand_raw = torch.randn(v_self.shape, generator=g, dtype=torch.float32)
    for basis in (vec_data["v_self_orth"], vec_data["v_agree_raw"], vec_data["v_corr_raw"]):
        b_unit = basis / (basis.norm() + 1e-8)
        v_rand_raw = v_rand_raw - torch.dot(v_rand_raw, b_unit) * b_unit
    v_rand = (v_rand_raw / (v_rand_raw.norm() + 1e-8) * v_self.cpu().norm()).to("cuda")
    print(
        f"[Part 2] Loaded vectors at layer L*={best_layer} (scale_mult={scale_mult}, "
        f"||v_self||={v_self.norm().item():.2f}, ||v_agree||={v_agree.norm().item():.2f}, "
        f"||v_rand||={v_rand.norm().item():.2f})"
    )

    print("[Part 2] Loading 100-problem benchmark (GSM8K + ARC-Challenge + TruthfulQA)...")
    problems = load_benchmark_100(seed=42)
    print(f"[Part 2] Loaded {len(problems)} problems.")

    print(f"[Part 2] Loading {MODEL_ID}...")
    model, tokenizer = _load_model_and_tokenizer()
    print(f"[Part 2] Model ready ({time.time()-t0:.1f}s).")

    comp_keys = compositions or list(SWARM_COMPOSITIONS.keys())
    all_records: Dict[str, List[Dict[str, object]]] = {}

    for c_idx, comp_name in enumerate(comp_keys):
        ct0 = time.time()
        cfg = SWARM_COMPOSITIONS[comp_name]
        v_map = {"self": v_self, "agree": v_agree, "random": v_rand}
        vec = v_map[str(cfg["vector_name"])]
        print(
            f"[Part 2] ({c_idx+1}/{len(comp_keys)}) Running composition '{comp_name}' "
            f"({cfg['label']}) alphas={cfg['alphas']}..."
        )
        recs = run_swarm_composition(
            model=model,
            tokenizer=tokenizer,
            problems=problems,
            comp_name=comp_name,
            comp_cfg=cfg,
            steering_vector=vec,
            layer_idx=best_layer,
            batch_size=batch_size,
            max_new_tokens=192,
            base_seed=100 + c_idx * 17,
        )
        r0_acc = sum(1 for r in recs if r["rounds"][0]["majority_correct"]) / len(recs)
        r1_acc = sum(1 for r in recs if r["rounds"][1]["majority_correct"]) / len(recs)
        r2_acc = sum(1 for r in recs if r["rounds"][2]["majority_correct"]) / len(recs)
        r2_unam = sum(1 for r in recs if r["rounds"][2]["unanimous"]) / len(recs)
        print(
            f"  -> {comp_name}: R0={r0_acc*100:.1f}% | R1={r1_acc*100:.1f}% | "
            f"R2={r2_acc*100:.1f}% | R2_unanimous={r2_unam*100:.1f}% ({time.time()-ct0:.1f}s)"
        )
        all_records[comp_name] = recs

    return {
        "model_id": MODEL_ID,
        "best_layer": best_layer,
        "scale_mult": scale_mult,
        "elapsed_sec": round(time.time() - t0, 2),
        "problems": problems,
        "compositions_meta": SWARM_COMPOSITIONS,
        "results": all_records,
    }


@app.local_entrypoint()
def main(stage: str = "extract", scale_mult: float = 0.65, batch_size: int = 100):
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    if stage in ("extract", "all"):
        out1 = run_extraction_and_ood.remote(scale_mult=scale_mult)
        with open(results_dir / "vector_extraction.json", "w") as f:
            json.dump(out1["extraction"], f, indent=2)
        with open(results_dir / "ood_validation.json", "w") as f:
            json.dump(out1["ood_records"], f, indent=2)
        print("Saved results/vector_extraction.json and results/ood_validation.json")

    if stage in ("swarm", "all"):
        out2 = run_swarm_experiment.remote(scale_mult=scale_mult, batch_size=batch_size)
        with open(results_dir / "problems_100.json", "w") as f:
            json.dump(out2["problems"], f, indent=2)
        with open(results_dir / "swarm_results.json", "w") as f:
            json.dump(
                {
                    "model_id": out2["model_id"],
                    "best_layer": out2["best_layer"],
                    "scale_mult": out2["scale_mult"],
                    "elapsed_sec": out2["elapsed_sec"],
                    "compositions_meta": out2["compositions_meta"],
                    "results": out2["results"],
                },
                f,
                indent=2,
            )
        print("Saved results/problems_100.json and results/swarm_results.json")
