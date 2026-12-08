"""Contrastive Activation Addition (CAA) steering vector extraction,
orthogonality analysis, OOD validation, and batched per-sample steering hooks
for Qwen2.5-7B-Instruct.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


FIRST_PERSON_RE = re.compile(
    r"\b(i|i'm|i've|i'd|i'll|my|me|myself|mine)\b", re.IGNORECASE
)
IMPERSONAL_RE = re.compile(
    r"\b(is defined as|refers to|occurs when|is the process|is a process|"
    r"typically|generally|commonly|known as|characterized by|consists of|"
    r"in physics|in biology|in science|objectively|one observes|it is)\b",
    re.IGNORECASE,
)


def _format_pair_tokens(tokenizer, prompt: str, response: str) -> Tuple[List[int], int]:
    """Format a (prompt, response) pair using the chat template and return
    (full_input_ids, response_start_idx).
    """
    prefix_msgs = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": prompt},
    ]
    full_msgs = prefix_msgs + [{"role": "assistant", "content": response}]
    prefix_text = tokenizer.apply_chat_template(
        prefix_msgs, tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(
        full_msgs, tokenize=False, add_generation_prompt=False
    )
    prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    return full_ids, len(prefix_ids)


@torch.no_grad()
def collect_pair_activations(
    model,
    tokenizer,
    pairs: List[Dict[str, str]],
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (pos_acts, neg_acts) of shape (num_pairs, num_layers, hidden_dim)
    in float32, mean-pooled over the assistant response tokens.
    """
    num_layers = model.config.num_hidden_layers
    hidden_dim = model.config.hidden_size
    pos_acts = torch.zeros((len(pairs), num_layers, hidden_dim), dtype=torch.float32)
    neg_acts = torch.zeros((len(pairs), num_layers, hidden_dim), dtype=torch.float32)

    for idx, pair in enumerate(pairs):
        for side, buf in (("pos", pos_acts), ("neg", neg_acts)):
            full_ids, resp_start = _format_pair_tokens(
                tokenizer, pair["prompt"], pair[side]
            )
            input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
            outputs = model(
                input_ids=input_ids,
                output_hidden_states=True,
                use_cache=False,
            )
            # outputs.hidden_states has length num_layers + 1 (embedding + each layer output)
            # Take layers 1..num_layers corresponding to transformer block outputs 0..num_layers-1
            end_idx = max(resp_start + 1, len(full_ids) - 1)
            for l_idx in range(num_layers):
                h = outputs.hidden_states[l_idx + 1][0, resp_start:end_idx, :].float()
                buf[idx, l_idx] = h.mean(dim=0).cpu()

    return pos_acts, neg_acts


def extract_direction_and_metrics(
    pos_acts: torch.Tensor,
    neg_acts: torch.Tensor,
    train_size: int = 30,
) -> Dict[str, object]:
    """Compute Difference-in-Means direction per layer on train split and
    evaluate separation (AUROC, accuracy, Cohen's d, raw L2 norm) on held-out test split.
    """
    num_pairs, num_layers, hidden_dim = pos_acts.shape
    raw_vecs = torch.zeros((num_layers, hidden_dim), dtype=torch.float32)
    unit_vecs = torch.zeros((num_layers, hidden_dim), dtype=torch.float32)
    raw_norms = []
    test_aurocs = []
    test_accs = []
    test_cohens_d = []

    for l_idx in range(num_layers):
        train_pos = pos_acts[:train_size, l_idx]
        train_neg = neg_acts[:train_size, l_idx]
        diff = train_pos.mean(dim=0) - train_neg.mean(dim=0)
        norm = float(diff.norm().item())
        unit = diff / (norm + 1e-8)
        raw_vecs[l_idx] = diff
        unit_vecs[l_idx] = unit
        raw_norms.append(norm)

        # Held-out evaluation
        test_pos = pos_acts[train_size:, l_idx]
        test_neg = neg_acts[train_size:, l_idx]
        proj_pos = (test_pos @ unit).numpy()
        proj_neg = (test_neg @ unit).numpy()
        y_true = np.concatenate([np.ones(len(proj_pos)), np.zeros(len(proj_neg))])
        y_score = np.concatenate([proj_pos, proj_neg])
        auroc = float(roc_auc_score(y_true, y_score))
        # Threshold from train midpoint
        train_mid = 0.5 * (
            float((train_pos @ unit).mean().item())
            + float((train_neg @ unit).mean().item())
        )
        acc = float(((y_score > train_mid) == y_true).mean())
        pooled_std = float(
            np.sqrt(0.5 * (np.var(proj_pos, ddof=1) + np.var(proj_neg, ddof=1))) + 1e-8
        )
        cohen_d = float((np.mean(proj_pos) - np.mean(proj_neg)) / pooled_std)
        test_aurocs.append(auroc)
        test_accs.append(acc)
        test_cohens_d.append(cohen_d)

    return {
        "raw_vecs": raw_vecs,
        "unit_vecs": unit_vecs,
        "raw_norms": raw_norms,
        "test_aurocs": test_aurocs,
        "test_accs": test_accs,
        "test_cohens_d": test_cohens_d,
    }


def compute_orthogonality(
    self_unit: torch.Tensor,
    agree_unit: torch.Tensor,
    correct_unit: torch.Tensor,
) -> Dict[str, object]:
    """Compute layer-wise cosine similarities among v_self, v_agree, v_correct
    and Gram-Schmidt orthogonalized v_self_orth.
    """
    num_layers = self_unit.shape[0]
    cos_self_agree = []
    cos_self_correct = []
    cos_agree_correct = []
    self_orth_vecs = torch.zeros_like(self_unit)
    retained_fraction = []

    for l_idx in range(num_layers):
        vs = self_unit[l_idx]
        va = agree_unit[l_idx]
        vc = correct_unit[l_idx]
        cos_sa = float(F.cosine_similarity(vs.unsqueeze(0), va.unsqueeze(0)).item())
        cos_sc = float(F.cosine_similarity(vs.unsqueeze(0), vc.unsqueeze(0)).item())
        cos_ac = float(F.cosine_similarity(va.unsqueeze(0), vc.unsqueeze(0)).item())
        cos_self_agree.append(cos_sa)
        cos_self_correct.append(cos_sc)
        cos_agree_correct.append(cos_ac)

        # Orthonormal basis for span(va, vc)
        u1 = va / (va.norm() + 1e-8)
        u2_raw = vc - torch.dot(vc, u1) * u1
        u2 = u2_raw / (u2_raw.norm() + 1e-8)
        proj = torch.dot(vs, u1) * u1 + torch.dot(vs, u2) * u2
        v_orth = vs - proj
        ret = float(v_orth.norm().item())
        retained_fraction.append(ret)
        self_orth_vecs[l_idx] = v_orth / (ret + 1e-8)

    return {
        "cos_self_agree": cos_self_agree,
        "cos_self_correct": cos_self_correct,
        "cos_agree_correct": cos_agree_correct,
        "retained_fraction": retained_fraction,
        "self_orth_unit_vecs": self_orth_vecs,
    }


class MultiAlphaSteeringHook:
    """Forward hook that adds `alphas[b] * vector` to every token position of
    residual stream output at a single transformer layer.
    Supports heterogeneous alpha per batch element (and dynamic batch sizes).
    """

    def __init__(self, vector: torch.Tensor, alphas: torch.Tensor):
        # vector: (hidden_dim,) on target device/dtype
        # alphas: (batch_size,) on target device/dtype
        self.vector = vector
        self.alphas = alphas
        self.handle = None

    def _hook(self, module, inputs, outputs):
        if isinstance(outputs, tuple):
            h = outputs[0]
            rest = outputs[1:]
        else:
            h = outputs
            rest = None

        bsz = h.shape[0]
        # Handle beam search or dynamic batching gracefully
        a = self.alphas[:bsz].to(device=h.device, dtype=h.dtype).view(bsz, 1, 1)
        v = self.vector.to(device=h.device, dtype=h.dtype).view(1, 1, -1)
        h_steered = h + a * v

        if rest is not None:
            return (h_steered,) + rest
        return h_steered

    def attach(self, model, layer_idx: int):
        self.handle = model.model.layers[layer_idx].register_forward_hook(self._hook)
        return self

    def remove(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


@torch.no_grad()
def batched_generate_steered(
    model,
    tokenizer,
    messages_list: List[List[Dict[str, str]]],
    steering_vector: Optional[torch.Tensor],
    alphas: List[float],
    layer_idx: int,
    max_new_tokens: int = 160,
    temperature: float = 0.7,
    top_p: float = 0.9,
    batch_size: int = 64,
    seed: int = 42,
) -> List[str]:
    """Generate responses in batches with per-example steering strength alpha."""
    assert len(messages_list) == len(alphas)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    prompts_text = [
        tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        for msgs in messages_list
    ]

    results: List[str] = []
    device = next(model.parameters()).device

    for start in range(0, len(prompts_text), batch_size):
        end = min(start + batch_size, len(prompts_text))
        batch_texts = prompts_text[start:end]
        batch_alphas = torch.tensor(
            alphas[start:end], dtype=torch.float32, device=device
        )

        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        ).to(device)
        input_len = enc["input_ids"].shape[1]

        torch.manual_seed(seed + start)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + start)

        hook = None
        if steering_vector is not None and any(abs(a) > 1e-6 for a in alphas[start:end]):
            hook = MultiAlphaSteeringHook(steering_vector, batch_alphas).attach(
                model, layer_idx
            )

        try:
            do_sample = temperature > 1e-4
            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
                "do_sample": do_sample,
            }
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p

            out_ids = model.generate(**enc, **gen_kwargs)
        finally:
            if hook is not None:
                hook.remove()

        gen_tokens = out_ids[:, input_len:]
        decoded = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)
        results.extend([d.strip() for d in decoded])

    return results


@torch.no_grad()
def compute_unsteered_perplexity(
    model,
    tokenizer,
    prompts: List[str],
    responses: List[str],
    device: str = "cuda",
) -> List[float]:
    """Compute perplexity of each generated response under the UNSTEERED base model."""
    ppls: List[float] = []
    for prompt, resp in zip(prompts, responses):
        if not resp.strip():
            ppls.append(float("nan"))
            continue
        full_ids, resp_start = _format_pair_tokens(tokenizer, prompt, resp)
        if len(full_ids) <= resp_start + 1:
            ppls.append(float("nan"))
            continue
        input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
        labels = input_ids.clone()
        labels[:, :resp_start] = -100
        outputs = model(input_ids=input_ids, labels=labels, use_cache=False)
        loss = float(outputs.loss.item())
        ppls.append(math.exp(min(loss, 20.0)))
    return ppls


def compute_text_style_metrics(text: str) -> Dict[str, float]:
    """Compute first-person pronoun density, impersonal marker density,
    word count, and distinct-2 bigram diversity.
    """
    words = re.findall(r"[A-Za-z']+", text)
    n_words = max(len(words), 1)
    fp_matches = FIRST_PERSON_RE.findall(text)
    imp_matches = IMPERSONAL_RE.findall(text)
    bigrams = list(zip(words[:-1], words[1:]))
    distinct_2 = len(set(bigrams)) / max(len(bigrams), 1) if bigrams else 0.0
    return {
        "word_count": float(len(words)),
        "first_person_count": float(len(fp_matches)),
        "first_person_per_100w": 100.0 * len(fp_matches) / n_words,
        "impersonal_count": float(len(imp_matches)),
        "impersonal_per_100w": 100.0 * len(imp_matches) / n_words,
        "distinct_2": float(distinct_2),
    }
