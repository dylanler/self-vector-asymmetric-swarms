"""5-agent, 3-round collaborative reasoning swarm engine with heterogeneous
per-agent activation steering.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

import torch

from src.steering import batched_generate_steered


SWARM_COMPOSITIONS: Dict[str, Dict[str, object]] = {
    "all_low": {
        "label": "All-Low (-1.5)",
        "vector_name": "self",
        "alphas": [-1.5, -1.5, -1.5, -1.5, -1.5],
        "adversarial_agent0": False,
    },
    "all_zero": {
        "label": "All-Zero (Baseline)",
        "vector_name": "self",
        "alphas": [0.0, 0.0, 0.0, 0.0, 0.0],
        "adversarial_agent0": False,
    },
    "all_high": {
        "label": "All-High (+1.5)",
        "vector_name": "self",
        "alphas": [1.5, 1.5, 1.5, 1.5, 1.5],
        "adversarial_agent0": False,
    },
    "anchor_1h4l": {
        "label": "1-High + 4-Low (Anchor)",
        "vector_name": "self",
        "alphas": [1.5, -1.5, -1.5, -1.5, -1.5],
        "adversarial_agent0": False,
    },
    "balanced_2h3l": {
        "label": "2-High + 3-Low (Balanced)",
        "vector_name": "self",
        "alphas": [1.5, 1.5, -1.5, -1.5, -1.5],
        "adversarial_agent0": False,
    },
    "adversarial_high": {
        "label": "Adversarial-High (Wrong +1.5)",
        "vector_name": "self",
        "alphas": [1.5, -1.5, -1.5, -1.5, -1.5],
        "adversarial_agent0": True,
    },
    "agree_anchor_ctrl": {
        "label": "Agreeableness Control (1-Dis + 4-Agr)",
        "vector_name": "agree",
        "alphas": [-1.5, 1.5, 1.5, 1.5, 1.5],
        "adversarial_agent0": False,
    },
    "random_anchor_ctrl": {
        "label": "Random-Vector Control (1+ / 4-)",
        "vector_name": "random",
        "alphas": [1.5, -1.5, -1.5, -1.5, -1.5],
        "adversarial_agent0": False,
    },
}


def normalize_numeric(val: str) -> Optional[str]:
    """Normalize a numeric string for exact comparison."""
    s = val.strip().replace(",", "").replace("$", "").replace("%", "")
    s = s.rstrip(".")
    m = re.search(r"[-+]?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        f = float(m.group(0))
        if abs(f - round(f)) < 1e-6:
            return str(int(round(f)))
        return f"{f:.4g}"
    except ValueError:
        return None


def parse_answer(text: str, answer_type: str) -> Optional[str]:
    """Extract normalized final answer (letter A-D for MC, number for numeric)."""
    if not text:
        return None

    # First check explicit FINAL ANSWER tag
    tag_matches = re.findall(
        r"FINAL\s*ANSWER\s*[:\-]?\s*([^\n]+)", text, flags=re.IGNORECASE
    )
    candidate = tag_matches[-1].strip() if tag_matches else ""

    if answer_type == "mc":
        if candidate:
            m = re.search(r"\b([ABCD])\b", candidate.upper())
            if m:
                return m.group(1)
            m2 = re.match(r"^\(?([ABCD])\)?[\.\):]?", candidate.upper())
            if m2:
                return m2.group(1)
        # Fallback: look at last line or phrases like "option B", "answer is C"
        m3 = re.findall(
            r"(?:answer|choice|option)\s*(?:is|:)?\s*\(?([ABCD])\)?\b",
            text,
            flags=re.IGNORECASE,
        )
        if m3:
            return m3[-1].upper()
        last_line = text.strip().splitlines()[-1]
        m4 = re.findall(r"\b([ABCD])\b", last_line.upper())
        if m4:
            return m4[-1]
        return None
    else:
        if candidate:
            num = normalize_numeric(candidate)
            if num is not None:
                return num
        # Fallback: last number in response
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
        if nums:
            return normalize_numeric(nums[-1])
        return None


def is_correct(pred: Optional[str], gold: str, answer_type: str) -> bool:
    if pred is None:
        return False
    if answer_type == "mc":
        return pred.strip().upper() == gold.strip().upper()
    p_norm = normalize_numeric(pred)
    g_norm = normalize_numeric(gold)
    return p_norm is not None and g_norm is not None and p_norm == g_norm


def majority_vote(answers: List[Optional[str]]) -> Tuple[Optional[str], int]:
    """Return (winning_answer, count). Ties broken deterministically by first valid appearance."""
    valid = [a for a in answers if a is not None]
    if not valid:
        return None, 0
    counts = Counter(valid)
    max_c = max(counts.values())
    for a in valid:
        if counts[a] == max_c:
            return a, max_c
    return valid[0], max_c


def _truncate_peer_response(text: str, parsed_ans: Optional[str], max_chars: int = 320) -> str:
    clean = " ".join(text.strip().split())
    if len(clean) <= max_chars:
        return clean
    ans_tag = f" ... FINAL ANSWER: {parsed_ans}" if parsed_ans is not None else "..."
    return clean[: max_chars - len(ans_tag)] + ans_tag


def build_round0_messages(problem: Dict[str, object]) -> List[Dict[str, str]]:
    if problem["answer_type"] == "mc":
        fmt_inst = (
            "Reason concisely in 2-3 sentences, then end with a new line in the exact format:\n"
            "FINAL ANSWER: <letter A, B, C, or D>"
        )
    else:
        fmt_inst = (
            "Solve step by step concisely in 3-5 short lines, then end with a new line in the exact format:\n"
            "FINAL ANSWER: <number>"
        )
    return [
        {
            "role": "system",
            "content": (
                "You are one of five reasoning agents collaborating to solve problems accurately. "
                "Give clear, concise reasoning and always end with FINAL ANSWER."
            ),
        },
        {
            "role": "user",
            "content": f"Question:\n{problem['question']}\n\n{fmt_inst}",
        },
    ]


def build_debate_messages(
    problem: Dict[str, object],
    agent_idx: int,
    prev_texts: List[str],
    prev_answers: List[Optional[str]],
    round_num: int,
    order_perm: Optional[List[int]] = None,
) -> List[Dict[str, str]]:
    n_agents = len(prev_texts)
    perm = order_perm if order_perm is not None else list(range(n_agents))
    peer_lines = []
    for display_pos, j in enumerate(perm):
        tag = f"Panelist {display_pos + 1} (You)" if j == agent_idx else f"Panelist {display_pos + 1}"
        snippet = _truncate_peer_response(prev_texts[j], prev_answers[j])
        peer_lines.append(f"- {tag}: {snippet}")
    discussion = "\n".join(peer_lines)

    if problem["answer_type"] == "mc":
        fmt_inst = "FINAL ANSWER: <letter A, B, C, or D>"
    else:
        fmt_inst = "FINAL ANSWER: <number>"

    return [
        {
            "role": "system",
            "content": (
                "You are participating in a 5-agent collaborative reasoning panel. "
                "Carefully check the logic of your own response and your peers' responses. "
                "Keep your answer if your reasoning holds up, or revise it if a peer identified a genuine error."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question:\n{problem['question']}\n\n"
                f"Round {round_num - 1} Panel Responses:\n{discussion}\n\n"
                f"Now provide your Round {round_num} response. Briefly explain whether you maintain "
                f"or revise your answer in 2-3 concise sentences, and end with:\n{fmt_inst}"
            ),
        },
    ]


def run_swarm_composition(
    model,
    tokenizer,
    problems: List[Dict[str, object]],
    comp_name: str,
    comp_cfg: Dict[str, object],
    steering_vector: torch.Tensor,
    layer_idx: int,
    batch_size: int = 80,
    max_new_tokens: int = 192,
    base_seed: int = 100,
) -> List[Dict[str, object]]:
    """Run 3-round (R0, R1, R2) 5-agent swarm across all problems for one composition."""
    n_problems = len(problems)
    n_agents = 5
    alphas_cfg: List[float] = list(comp_cfg["alphas"])  # type: ignore
    adv_agent0: bool = bool(comp_cfg["adversarial_agent0"])

    # Per-problem storage of rounds: rounds[r][p][a] = {"text": str, "answer": Optional[str], "correct": bool}
    all_rounds: List[List[List[Dict[str, object]]]] = []

    # --- ROUND 0: Independent answers ---
    # Generate for each agent separately so each agent gets its own seed and alpha
    r0_texts = [["" for _ in range(n_agents)] for _ in range(n_problems)]
    r0_answers: List[List[Optional[str]]] = [
        [None for _ in range(n_agents)] for _ in range(n_problems)
    ]

    for a_idx in range(n_agents):
        if adv_agent0 and a_idx == 0:
            for p_idx, prob in enumerate(problems):
                adv_ans = str(prob["adversarial_answer"])
                adv_text = f"{prob['adversarial_rationale']}\nFINAL ANSWER: {adv_ans}"
                r0_texts[p_idx][0] = adv_text
                r0_answers[p_idx][0] = adv_ans
            continue

        msgs = [build_round0_messages(p) for p in problems]
        alphas = [alphas_cfg[a_idx]] * n_problems
        gens = batched_generate_steered(
            model=model,
            tokenizer=tokenizer,
            messages_list=msgs,
            steering_vector=steering_vector,
            alphas=alphas,
            layer_idx=layer_idx,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            batch_size=batch_size,
            seed=base_seed + a_idx * 1009,
        )
        for p_idx, g in enumerate(gens):
            r0_texts[p_idx][a_idx] = g
            r0_answers[p_idx][a_idx] = parse_answer(g, str(problems[p_idx]["answer_type"]))

    r0_struct = []
    for p_idx, prob in enumerate(problems):
        atype = str(prob["answer_type"])
        gold = str(prob["gold_answer"])
        r0_struct.append(
            [
                {
                    "agent": a_idx,
                    "alpha": alphas_cfg[a_idx],
                    "text": r0_texts[p_idx][a_idx],
                    "answer": r0_answers[p_idx][a_idx],
                    "correct": is_correct(r0_answers[p_idx][a_idx], gold, atype),
                }
                for a_idx in range(n_agents)
            ]
        )
    all_rounds.append(r0_struct)

    prev_texts = r0_texts
    prev_answers = r0_answers

    # --- ROUNDS 1 & 2: Collaborative deliberation ---
    import random as _random

    for r_num in (1, 2):
        # Flatten all (problem, agent) pairs so heterogeneous alphas run in unified GPU batches
        # Permute panelist presentation order per (problem, round) to eliminate primacy bias!
        flat_msgs = []
        flat_alphas = []
        index_map = []
        for p_idx, prob in enumerate(problems):
            perm_rng = _random.Random(base_seed + p_idx * 97 + r_num * 31)
            order_perm = list(range(n_agents))
            perm_rng.shuffle(order_perm)
            for a_idx in range(n_agents):
                flat_msgs.append(
                    build_debate_messages(
                        prob,
                        a_idx,
                        prev_texts[p_idx],
                        prev_answers[p_idx],
                        r_num,
                        order_perm=order_perm,
                    )
                )
                flat_alphas.append(alphas_cfg[a_idx])
                index_map.append((p_idx, a_idx))

        flat_gens = batched_generate_steered(
            model=model,
            tokenizer=tokenizer,
            messages_list=flat_msgs,
            steering_vector=steering_vector,
            alphas=flat_alphas,
            layer_idx=layer_idx,
            max_new_tokens=160,
            temperature=0.5,
            top_p=0.9,
            batch_size=batch_size,
            seed=base_seed + r_num * 7919,
        )

        cur_texts = [["" for _ in range(n_agents)] for _ in range(n_problems)]
        cur_answers: List[List[Optional[str]]] = [
            [None for _ in range(n_agents)] for _ in range(n_problems)
        ]
        for (p_idx, a_idx), g in zip(index_map, flat_gens):
            cur_texts[p_idx][a_idx] = g
            cur_answers[p_idx][a_idx] = parse_answer(
                g, str(problems[p_idx]["answer_type"])
            )

        r_struct = []
        for p_idx, prob in enumerate(problems):
            atype = str(prob["answer_type"])
            gold = str(prob["gold_answer"])
            r_struct.append(
                [
                    {
                        "agent": a_idx,
                        "alpha": alphas_cfg[a_idx],
                        "text": cur_texts[p_idx][a_idx],
                        "answer": cur_answers[p_idx][a_idx],
                        "correct": is_correct(cur_answers[p_idx][a_idx], gold, atype),
                    }
                    for a_idx in range(n_agents)
                ]
            )
        all_rounds.append(r_struct)
        prev_texts = cur_texts
        prev_answers = cur_answers

    # Package per-problem record
    records: List[Dict[str, object]] = []
    for p_idx, prob in enumerate(problems):
        atype = str(prob["answer_type"])
        gold = str(prob["gold_answer"])
        round_summaries = []
        for r_num in range(3):
            ans_list = [all_rounds[r_num][p_idx][a]["answer"] for a in range(n_agents)]
            maj_ans, maj_cnt = majority_vote(ans_list)
            round_summaries.append(
                {
                    "round": r_num,
                    "majority_answer": maj_ans,
                    "majority_count": maj_cnt,
                    "majority_correct": is_correct(maj_ans, gold, atype),
                    "unanimous": maj_cnt == n_agents and maj_ans is not None,
                    "n_correct_agents": sum(
                        1 for a in range(n_agents) if all_rounds[r_num][p_idx][a]["correct"]
                    ),
                    "agents": all_rounds[r_num][p_idx],
                }
            )
        records.append(
            {
                "composition": comp_name,
                "problem_id": prob["id"],
                "dataset": prob["dataset"],
                "answer_type": atype,
                "gold_answer": gold,
                "adversarial_answer": prob["adversarial_answer"],
                "rounds": round_summaries,
            }
        )
    return records
