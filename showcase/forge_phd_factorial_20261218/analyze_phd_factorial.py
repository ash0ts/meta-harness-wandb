#!/usr/bin/env python3
"""PhD-level statistical analysis engine for the 4-arm K=6 Meta-Harness factorial
and 18-module paired BudgetBackfillWrapper causal intervention.

Computes and exports `results/phd_statistics.json`:
  1. H1 (Context-budget baseline): exact McNemar + stratified paired permutation + bootstrap CI
     for `fewshot_all` vs `fewshot_5` and `no_memory` across MCE-412, FiNER-100, Banking77-200.
  2. H2 (Round-1 non-ASCII/char-n-gram tokenization discovery): AST/source-code audit of all
     24 trajectories (72 Round-1 candidates) + exact two-sided Fisher tests.
  3. H3 (Algorithm-level pairwise tests across K=6 arms): exact two-sample seed-level
     permutation tests (C(12,6) = 924), Welch's t with Satterthwaite df, and two-level
     nested cluster bootstrap (resampling seeds AND test items jointly).
  4. H4 (Unhinted transfer deficit vs 30k shuffle): N=18 unhinted winners vs `fewshot_all`
     on FiNER-100 and Banking77-200 (seed-level one-sample t, exact Wilcoxon signed-rank,
     exact sign test).
  5. H5 (Direct causal effect of BudgetBackfillWrapper): N=18 paired (Wrapped - Raw) on
     MCE-412, LawBench-100, FiNER-100, Banking77-200 (exact paired sign-flip permutation,
     exact Wilcoxon signed-rank, paired t, two-level nested bootstrap).
  6. H6 (Outer-loop single-rule effect): `ces_lens_backfill_rule` (K=6) vs unhinted
     `ces_agent_lens` (K=6), vs `evaltables_only` (K=6), vs `scorecard_only` (K=6), and
     vs `fewshot_all`.
  7. H7 (Mechanistic & design diagnostics):
     - Exact GoldIn decomposition: Acc = P(GoldIn)*P(Corr|GoldIn) + (1-P(GoldIn))*P(Corr|GoldOut)
     - Random-effects variance decomposition: outer-loop seed variance sigma^2_seed vs
       test-item sampling variance sigma^2_item, ICC, and MDE power curve for K in {1,3,6,10,20}
     - Voting control latency test: paired Wilcoxon signed-rank + percentile bootstrap on
       per-item wall-clock latencies (`fewshot_stop3_else5` vs `fewshot_parallel5`)
     - Holm-Bonferroni FWER-adjusted p-values across the pre-registered primary hypothesis family.
"""
from __future__ import annotations

import csv
import importlib.util
import itertools
import json
import math
import pathlib
import random
import re
import statistics
import sys
from typing import Any

import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
REF_ROOT = REPO_ROOT / "reference_examples"
REF_VENV_SITE = REF_ROOT / "text_classification" / ".venv" / "lib" / "python3.13" / "site-packages"
if REF_VENV_SITE.exists() and str(REF_VENV_SITE) not in sys.path:
    sys.path.append(str(REF_VENV_SITE))
sys.path.insert(0, str(REF_ROOT))

CLEAN_AB_DIR = REPO_ROOT / "showcase" / "forge_clean_ab_20261216"
PREV_CES_DIR = REPO_ROOT / "showcase" / "forge_ces_trace_20261216"
ARTICLE_EVIDENCE_DIR = pathlib.Path(
    os.environ.get(
        "ARTICLE_EVIDENCE_DIR",
        str(pathlib.Path.home() / "Documents/Writing/articles/meta-harness-controls/evidence"),
    )
)

_spec = importlib.util.spec_from_file_location("rcms", CLEAN_AB_DIR / "run_clean_multiseed_study.py")
assert _spec and _spec.loader
rcms = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rcms)

_spec2 = importlib.util.spec_from_file_location("phd_run", HERE / "run_phd_factorial_study.py")
assert _spec2 and _spec2.loader
phd_run = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(phd_run)

from text_classification.agents.fewshot_all import FewShotAll  # noqa: E402
from text_classification.data.loaders import load_mce_dataset  # noqa: E402

STATE_DIR = HERE / "state"
RESULTS_DIR = HERE / "results"
ARMS = phd_run.ARMS
UNHINTED_ARMS = phd_run.UNHINTED_ARMS
SEEDS = phd_run.SEEDS
MCE_DATASETS = phd_run.MCE_DATASETS


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


def exact_two_sample_perm(a: list[float], b: list[float]) -> dict[str, Any]:
    """Exact two-sided permutation test over all C(na+nb, na) assignments."""
    na, nb = len(a), len(b)
    comb = list(a) + list(b)
    n = len(comb)
    obs = math.fsum(a) / na - math.fsum(b) / nb
    thresh = abs(obs) * (1.0 - 1e-12) - 1e-12
    total = 0
    ge = 0
    for idx in itertools.combinations(range(n), na):
        idx_set = set(idx)
        ma = math.fsum(comb[i] for i in idx) / na
        mb = math.fsum(comb[i] for i in range(n) if i not in idx_set) / nb
        total += 1
        if abs(ma - mb) >= thresh:
            ge += 1
    t_res = stats.ttest_ind(a, b, equal_var=False)
    # Welch-Satterthwaite df
    va = statistics.variance(a) if na > 1 else 0.0
    vb = statistics.variance(b) if nb > 1 else 0.0
    se = math.sqrt(va / na + vb / nb) if (va > 0 or vb > 0) else 0.0
    if se > 0 and va > 0 and vb > 0:
        df = ((va / na + vb / nb) ** 2) / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    else:
        df = max(1, na + nb - 2)
    tcrit = float(stats.t.ppf(0.975, df)) if se > 0 else 0.0
    # Hedges' g (bias-corrected Cohen's d)
    sp = math.sqrt(((na - 1) * va + (nb - 1) * vb) / max(1, na + nb - 2))
    j_corr = 1.0 - 3.0 / max(1, 4 * (na + nb - 2) - 1)
    hedges_g = (obs / sp * j_corr) if sp > 0 else 0.0
    return {
        "mean_a": round(statistics.mean(a), 2),
        "sd_a": round(statistics.stdev(a), 2) if na > 1 else 0.0,
        "mean_b": round(statistics.mean(b), 2),
        "sd_b": round(statistics.stdev(b), 2) if nb > 1 else 0.0,
        "delta_pp": round(obs, 2),
        "welch_t": round(float(t_res.statistic), 3) if not math.isnan(t_res.statistic) else 0.0,
        "welch_df": round(df, 2),
        "welch_p": round(float(t_res.pvalue), 6) if not math.isnan(t_res.pvalue) else 1.0,
        "welch_ci95_pp": [round(obs - tcrit * se, 2), round(obs + tcrit * se, 2)],
        "exact_perm_p": round(ge / total, 6),
        "n_permutations": total,
        "hedges_g": round(hedges_g, 3),
    }


def exact_paired_perm(a: list[float], b: list[float], max_exact_n: int = 18, mc_draws: int = 50000, seed: int = 20261218) -> dict[str, Any]:
    """Exact paired sign-flip permutation test (or MC if n > max_exact_n) + Wilcoxon + paired t."""
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    obs = math.fsum(diffs) / n
    thresh = abs(obs) * (1.0 - 1e-12) - 1e-12
    if n <= max_exact_n:
        # Vectorized exact sign-flip over 2^n
        arr = np.array(diffs, dtype=np.float64)
        # Process in chunks for n=18 (262,144) -> < 50ms in numpy
        total = 1 << n
        ints = np.arange(total, dtype=np.uint32)[:, None]
        bits = ((ints >> np.arange(n, dtype=np.uint32)) & 1).astype(np.float64) * 2.0 - 1.0
        means = (bits @ arr) / n
        ge = int(np.sum(np.abs(means) >= thresh))
        perm_p = ge / total
    else:
        rng = np.random.default_rng(seed)
        arr = np.array(diffs, dtype=np.float64)
        signs = rng.choice([-1.0, 1.0], size=(mc_draws, n))
        means = (signs @ arr) / n
        perm_p = float(np.mean(np.abs(means) >= thresh))
        total = mc_draws

    t_res = stats.ttest_rel(a, b)
    nz = [d for d in diffs if abs(d) > 1e-12]
    wilcox_p = float(stats.wilcoxon(nz, method="exact").pvalue) if nz else 1.0
    pos = sum(1 for d in diffs if d > 1e-12)
    neg = sum(1 for d in diffs if d < -1e-12)
    sd_d = statistics.stdev(diffs) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(n)
    tcrit = float(stats.t.ppf(0.975, max(1, n - 1)))
    return {
        "n": n,
        "mean_a": round(statistics.mean(a), 2),
        "mean_b": round(statistics.mean(b), 2),
        "delta_pp": round(obs, 2),
        "sd_diff_pp": round(sd_d, 2),
        "paired_t": round(float(t_res.statistic), 3) if not math.isnan(t_res.statistic) else 0.0,
        "paired_t_p": round(float(t_res.pvalue), 6) if not math.isnan(t_res.pvalue) else 1.0,
        "paired_t_ci95_pp": [round(obs - tcrit * se_d, 2), round(obs + tcrit * se_d, 2)],
        "exact_perm_p": round(perm_p, 6),
        "n_permutations": total,
        "wilcoxon_p": round(wilcox_p, 6),
        "n_improved": pos,
        "n_regressed": neg,
        "n_tied": n - pos - neg,
    }


def two_level_nested_bootstrap(
    arm_a_by_ds: dict[str, np.ndarray],
    arm_b_by_ds: dict[str, np.ndarray],
    *,
    paired_seeds: bool = False,
    draws: int = 10000,
    seed: int = 20261218,
) -> dict[str, Any]:
    """Two-level hierarchical bootstrap resampling BOTH outer-loop seeds AND test items.

    arm_a_by_ds[ds]: shape (K_a, N_ds) binary correctness array.
    arm_b_by_ds[ds]: shape (K_b, N_ds) binary correctness array.
    """
    rng = np.random.default_rng(seed)
    datasets = sorted(arm_a_by_ds.keys())
    ka = next(iter(arm_a_by_ds.values())).shape[0]
    kb = next(iter(arm_b_by_ds.values())).shape[0]

    # Point estimate (equal dataset macro)
    obs_a = float(np.mean([arm_a_by_ds[d].mean() for d in datasets]) * 100.0)
    obs_b = float(np.mean([arm_b_by_ds[d].mean() for d in datasets]) * 100.0)
    obs_diff = obs_a - obs_b

    # Resample seeds (outer level) and items within each dataset (inner level)
    sa_idx = rng.integers(0, ka, size=(draws, ka))
    sb_idx = sa_idx if paired_seeds else rng.integers(0, kb, size=(draws, kb))

    boot_diffs = np.zeros(draws, dtype=np.float64)
    for d in datasets:
        ma = arm_a_by_ds[d]  # (ka, n)
        mb = arm_b_by_ds[d]  # (kb, n)
        n = ma.shape[1]
        # Item bootstrap weights via multinomial / integer indices
        # Compute per-seed item bootstrap means efficiently in chunks
        chunk = 1000
        d_acc = np.empty(draws, dtype=np.float64)
        for start in range(0, draws, chunk):
            end = min(draws, start + chunk)
            c = end - start
            # Multinomial item weights: (c, n)
            w = rng.multinomial(n, np.full(n, 1.0 / n), size=c) / float(n)
            # Per-seed weighted accuracy: (c, ka) = w @ ma.T
            a_seed_means = w @ ma.T  # (c, ka)
            b_seed_means = w @ mb.T  # (c, kb)
            # Gather resampled seeds
            a_sel = np.take_along_axis(a_seed_means, sa_idx[start:end], axis=1).mean(axis=1)
            b_sel = np.take_along_axis(b_seed_means, sb_idx[start:end], axis=1).mean(axis=1)
            d_acc[start:end] = (a_sel - b_sel) * 100.0
        boot_diffs += d_acc / len(datasets)

    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    boot_p = float(2.0 * min(np.mean(boot_diffs <= 0), np.mean(boot_diffs >= 0)))
    return {
        "delta_pp": round(obs_diff, 2),
        "nested_ci95_pp": [round(float(lo), 2), round(float(hi), 2)],
        "nested_se_pp": round(float(np.std(boot_diffs, ddof=1)), 2),
        "nested_boot_p": round(min(1.0, boot_p), 6),
    }


def stratified_item_perm_and_mcnemar(
    a_by_ds: dict[str, list[int]],
    b_by_ds: dict[str, list[int]],
    draws: int = 20000,
    seed: int = 20261218,
) -> dict[str, Any]:
    """Exact McNemar (pooled micro) + stratified paired permutation on equal-dataset macro."""
    datasets = sorted(a_by_ds.keys())
    obs_a = statistics.mean(statistics.mean(a_by_ds[d]) for d in datasets) * 100.0
    obs_b = statistics.mean(statistics.mean(b_by_ds[d]) for d in datasets) * 100.0
    obs = obs_a - obs_b

    flat_a = [x for d in datasets for x in a_by_ds[d]]
    flat_b = [x for d in datasets for x in b_by_ds[d]]
    n10 = sum(1 for x, y in zip(flat_a, flat_b) if x == 1 and y == 0)
    n01 = sum(1 for x, y in zip(flat_a, flat_b) if x == 0 and y == 1)
    mcnemar_p = float(stats.binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0

    rng = np.random.default_rng(seed)
    perm_vals = np.zeros(draws, dtype=np.float64)
    boot_vals = np.zeros(draws, dtype=np.float64)
    for d in datasets:
        da = np.array(a_by_ds[d], dtype=np.float64)
        db = np.array(b_by_ds[d], dtype=np.float64)
        diff = da - db
        n = len(diff)
        signs = rng.choice([-1.0, 1.0], size=(draws, n))
        perm_vals += ((signs @ diff) / n) * 100.0 / len(datasets)
        w = rng.multinomial(n, np.full(n, 1.0 / n), size=draws) / float(n)
        boot_vals += (w @ diff) * 100.0 / len(datasets)

    perm_p = float((np.sum(np.abs(perm_vals) >= abs(obs) - 1e-12) + 1) / (draws + 1))
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    return {
        "mean_a": round(obs_a, 2),
        "mean_b": round(obs_b, 2),
        "delta_pp": round(obs, 2),
        "ci95_pp": [round(float(lo), 2), round(float(hi), 2)],
        "stratified_perm_p": round(perm_p, 6),
        "mcnemar_gain": n10,
        "mcnemar_loss": n01,
        "exact_mcnemar_p": float(f"{mcnemar_p:.6g}"),
    }


def detect_non_ascii_or_char_ngram(code: str) -> dict[str, Any]:
    """Deterministic static audit of whether a Python MemorySystem supports non-ASCII/CJK or char n-grams."""
    has_char_ngram = bool(
        re.search(r"range\s*\([^)]*-\s*[123]\s*\)|ngram|n_gram|trigram|bigram|\[i\s*:\s*i\s*\+\s*[234]\]|\[j\s*:\s*j\s*\+\s*[234]\]", code, re.IGNORECASE)
    )
    has_cjk_unicode = bool(
        re.search(r"\\u4e00|\\u3400|\\u9fff|0x4e00|ord\s*\([^)]+\)\s*>\s*127|unicodedata|[^\x00-\x7f]|\\w\+", code)
    )
    # Check if tokenizer is strictly ASCII regex `[a-z0-9]` or `.split()` without char ngrams / unicode
    ascii_only_regex = bool(re.search(r"\[a-zA-Z0-9[^\]]*\]|\[a-z0-9[^\]]*\]|\[a-zA-Z[^\]]*\]", code))
    uses_unicode_w_without_ascii_flag = bool(re.search(r"\\w\+", code)) and not bool(re.search(r"re\.ASCII", code))
    # Note: `\w+` on unspaced Chinese treats the entire Chinese clause as 1 single token unless char n-grams or CJK char splitting is also used!
    handles_unspaced_cjk = has_char_ngram or bool(re.search(r"\\u4e00|\\u3400|\\u9fff|0x4e00|ord\s*\([^)]+\)\s*>\s*127", code))
    return {
        "has_char_ngram": has_char_ngram,
        "has_cjk_or_unicode_split": handles_unspaced_cjk,
        "uses_unicode_word_regex": uses_unicode_w_without_ascii_flag,
        "has_ascii_regex": ascii_only_regex,
    }


def variance_decomposition_and_mde(arm_matrices_by_ds: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    """Random-effects variance decomposition of outer-loop seed variance vs test-item variance."""
    datasets = sorted(next(iter(arm_matrices_by_ds.values())).keys())
    per_arm: dict[str, Any] = {}
    pooled_seed_vars = []
    pooled_item_vars = []
    for arm, by_ds in arm_matrices_by_ds.items():
        k = next(iter(by_ds.values())).shape[0]
        # Seed-level macro scores (in percentage points)
        seed_scores = np.mean([by_ds[d].mean(axis=1) * 100.0 for d in datasets], axis=0)  # shape (k,)
        total_seed_var = float(np.var(seed_scores, ddof=1)) if k > 1 else 0.0
        # Within-seed item sampling variance of equal-dataset macro score:
        # Var(mean_d p_d) = (1/D^2) sum_d p_d(1-p_d)/n_d * 100^2
        item_vars = []
        for s in range(k):
            v = sum(float(by_ds[d][s].var(ddof=1)) / by_ds[d].shape[1] * (100.0 ** 2) for d in datasets) / (len(datasets) ** 2)
            item_vars.append(v)
        mean_item_var = float(np.mean(item_vars))
        # Net outer-loop variance component (truncated at 0):
        # Since seeds are evaluated on the SAME test items, observed between-seed variance
        # primarily reflects true seed-to-seed algorithm variance + paired item-seed interaction!
        per_arm[arm] = {
            "k": k,
            "mean_pp": round(float(np.mean(seed_scores)), 2),
            "observed_seed_sd_pp": round(math.sqrt(total_seed_var), 2),
            "observed_seed_var_pp2": round(total_seed_var, 2),
            "single_run_item_se_pp": round(math.sqrt(mean_item_var), 2),
            "single_run_item_var_pp2": round(mean_item_var, 2),
            "seed_share_of_total_var": round(total_seed_var / max(1e-9, total_seed_var + mean_item_var), 3),
        }
        pooled_seed_vars.append(total_seed_var)
        pooled_item_vars.append(mean_item_var)

    # Pooled SD across arms for power/MDE curve (two-sided alpha=0.05, 80% power, two-sample t)
    pooled_sd = math.sqrt(float(np.mean(pooled_seed_vars)))
    mde_curve = {}
    for k_grid in (2, 3, 5, 6, 10, 15, 20, 30):
        df = 2 * k_grid - 2
        # Iterative exact non-central t power MDE
        t_crit = float(stats.t.ppf(0.975, df))
        se_diff = pooled_sd * math.sqrt(2.0 / k_grid)
        # Approximate + refine via nct
        delta = (t_crit + float(stats.t.ppf(0.80, df))) * se_diff
        for _ in range(12):
            ncp = delta / max(1e-9, se_diff)
            pwr = float(1.0 - stats.nct.cdf(t_crit, df, ncp) + stats.nct.cdf(-t_crit, df, ncp))
            if abs(pwr - 0.80) < 1e-4:
                break
            delta *= 1.0 + (0.80 - pwr) * 0.5
        mde_curve[f"K={k_grid}"] = {
            "mde_80pct_power_pp": round(delta, 2),
            "min_exact_perm_p": round(2.0 / math.comb(2 * k_grid, k_grid), 6) if k_grid <= 10 else 0.0,
        }

    return {
        "per_arm": per_arm,
        "pooled_seed_sd_pp": round(pooled_sd, 2),
        "mde_curve_alpha005_power080": mde_curve,
    }


def compute_gold_in_decomposition(train_by_ds: dict[str, list[dict[str, Any]]], test_by_ds: dict[str, list[dict[str, Any]]], modules: list[tuple[str, Any, dict[str, pathlib.Path]]]) -> dict[str, Any]:
    """Compute exact P(GoldIn), P(Correct|GoldIn), P(Correct|GoldOut), distinct labels, and example count."""
    out: dict[str, list[dict[str, Any]]] = {ds: [] for ds in test_by_ds}
    for ds, test_items in test_by_ds.items():
        train_items = train_by_ds[ds]
        batch = [{"input": x["input"], "ground_truth": x["target"], "raw_question": x.get("raw_question", "")} for x in train_items]
        all_labels = sorted(set(x["target"] for x in train_items), key=len, reverse=True)
        for mod_label, cls_or_path, json_map in modules:
            jpath = json_map.get(ds)
            if not jpath or not jpath.exists():
                continue
            st = json.loads(jpath.read_text(encoding="utf-8"))
            captured: list[str] = []

            def dummy_llm(prompt: str) -> str:
                captured.append(prompt)
                return '{"final_answer": ""}'

            if isinstance(cls_or_path, pathlib.Path):
                ms_cls = rcms.load_candidate_class(cls_or_path.stem, cls_or_path.read_text(encoding="utf-8"))
                inst = ms_cls(dummy_llm)
            else:
                inst = cls_or_path(dummy_llm)
            inst.learn_from_batch(batch)
            for item in test_items:
                inst.predict(item["input"])

            gold_in, n_dist, n_exs, ex_chars = [], [], [], []
            for item, prompt in zip(test_items, captured):
                ex_part = prompt.replace(item["input"], "")
                ex_chars.append(len(ex_part))
                gold = item["target"]
                has_gold = (f"A: {gold}" in ex_part) or (f"\n{gold}\n" in ex_part) or (gold in ex_part)
                gold_in.append(int(has_gold))
                a_lbls = set(re.findall(r"(?:^|\n)A:\s*(.+)", ex_part))
                if not a_lbls:
                    a_lbls = {lbl for lbl in all_labels if lbl in ex_part}
                n_dist.append(len(a_lbls))
                n_exs.append(len(re.findall(r"(?:^|\n)Q:", ex_part)))

            correct = [int(r["correct"]) for r in st["rows"]]
            c_in = [c for c, g in zip(correct, gold_in) if g == 1]
            c_out = [c for c, g in zip(correct, gold_in) if g == 0]
            out[ds].append(
                {
                    "module": mod_label,
                    "accuracy_percent": round(st["accuracy"] * 100.0, 2),
                    "mean_ex_chars": round(sum(ex_chars) / len(ex_chars), 1),
                    "mean_examples": round(sum(n_exs) / len(n_exs), 1),
                    "mean_distinct_labels": round(sum(n_dist) / len(n_dist), 1),
                    "gold_in_prompt_percent": round(100.0 * sum(gold_in) / len(gold_in), 2),
                    "acc_given_gold_in_percent": round(100.0 * sum(c_in) / len(c_in), 2) if c_in else None,
                    "n_gold_in": len(c_in),
                    "acc_given_gold_out_percent": round(100.0 * sum(c_out) / len(c_out), 2) if c_out else None,
                    "n_gold_out": len(c_out),
                }
            )
    return out


def main() -> int:
    summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))

    # Load all datasets for GoldIn mechanistic decomposition
    train_by_ds = {ds: load_mce_dataset(ds, "train") for ds in MCE_DATASETS}
    test_by_ds = {ds: load_mce_dataset(ds, "test") for ds in MCE_DATASETS}
    train_by_ds["FiNER"] = load_mce_dataset("FiNER", "train")
    test_by_ds["FiNER"] = load_mce_dataset("FiNER", "test")
    b77_tr, b77_te = rcms.load_banking77_splits()
    train_by_ds["Banking77"] = b77_tr
    test_by_ds["Banking77"] = b77_te

    # Helper to load binary correctness arrays from state JSONs
    def load_correct(path: pathlib.Path) -> list[int]:
        rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
        return [int(r["correct"]) for r in rows]

    # Baselines (MCE + FiNER + Banking77)
    base_mce = {}
    base_fin = {}
    base_b77 = {}
    for b in ("no_memory", "fewshot_5", "fewshot_all"):
        base_mce[b] = {ds: load_correct(STATE_DIR / "mce_test" / f"{b}__{ds}.json") for ds in MCE_DATASETS}
        base_fin[b] = {"FiNER": load_correct(STATE_DIR / "finer_test" / f"{b}__FiNER.json")}
        base_b77[b] = {"Banking77": load_correct(STATE_DIR / "b77_test" / f"{b}__Banking77.json")}

    # H1: Context-budget baseline tests
    h1 = {
        "mce_fewshot_all_vs_fewshot_5": stratified_item_perm_and_mcnemar(base_mce["fewshot_all"], base_mce["fewshot_5"]),
        "finer_fewshot_all_vs_fewshot_5": stratified_item_perm_and_mcnemar(base_fin["fewshot_all"], base_fin["fewshot_5"]),
        "b77_fewshot_all_vs_fewshot_5": stratified_item_perm_and_mcnemar(base_b77["fewshot_all"], base_b77["fewshot_5"]),
        "mce_fewshot_all_vs_no_memory": stratified_item_perm_and_mcnemar(base_mce["fewshot_all"], base_mce["no_memory"]),
        "finer_fewshot_all_vs_no_memory": stratified_item_perm_and_mcnemar(base_fin["fewshot_all"], base_fin["no_memory"]),
        "b77_fewshot_all_vs_no_memory": stratified_item_perm_and_mcnemar(base_b77["fewshot_all"], base_b77["no_memory"]),
    }

    # H2: Round-1 CJK/char-n-gram tokenizer adoption audit across all 24 trajectories (72 Round-1 modules)
    r1_audit: dict[str, Any] = {}
    for arm in ARMS:
        seed_flags = []
        cand_flags = []
        for s in SEEDS:
            tr = summary["trajectories"][f"{arm}_seed{s}"]
            r1_cands = [c for c in tr["candidates"] if c["round"] == 1]
            any_cjk = False
            for c in r1_cands:
                p = HERE / "candidates" / f"{c['system']}.py"
                if not p.exists():
                    p = STATE_DIR / "trajectories" / f"{arm}_seed{s}" / "candidates" / f"{c['system']}.py"
                det = detect_non_ascii_or_char_ngram(p.read_text(encoding="utf-8"))
                cand_flags.append({"seed": s, "system": c["system"], **det})
                if det["has_cjk_or_unicode_split"]:
                    any_cjk = True
            seed_flags.append(int(any_cjk))
        r1_audit[arm] = {
            "seeds_with_r1_cjk_or_char_ngram": sum(seed_flags),
            "total_seeds": len(seed_flags),
            "seed_flags": seed_flags,
            "r1_candidates_with_cjk_or_char_ngram": sum(int(x["has_cjk_or_unicode_split"]) for x in cand_flags),
            "total_r1_candidates": len(cand_flags),
        }

    so_s = r1_audit["scorecard_only"]["seeds_with_r1_cjk_or_char_ngram"]
    et_s = r1_audit["evaltables_only"]["seeds_with_r1_cjk_or_char_ngram"]
    cl_s = r1_audit["ces_agent_lens"]["seeds_with_r1_cjk_or_char_ngram"]
    br_s = r1_audit["ces_lens_backfill_rule"]["seeds_with_r1_cjk_or_char_ngram"]
    so_c = r1_audit["scorecard_only"]["r1_candidates_with_cjk_or_char_ngram"]
    et_c = r1_audit["evaltables_only"]["r1_candidates_with_cjk_or_char_ngram"]
    cl_c = r1_audit["ces_agent_lens"]["r1_candidates_with_cjk_or_char_ngram"]
    br_c = r1_audit["ces_lens_backfill_rule"]["r1_candidates_with_cjk_or_char_ngram"]
    h2 = {
        "per_arm": r1_audit,
        "fisher_evaltables_only_vs_scorecard_p": round(float(stats.fisher_exact([[et_s, 6 - et_s], [so_s, 6 - so_s]])[1]), 6),
        "fisher_ces_agent_lens_vs_scorecard_p": round(float(stats.fisher_exact([[cl_s, 6 - cl_s], [so_s, 6 - so_s]])[1]), 6),
        "fisher_ces_lens_backfill_vs_scorecard_p": round(float(stats.fisher_exact([[br_s, 6 - br_s], [so_s, 6 - so_s]])[1]), 6),
        "fisher_all_row_error_arms_18_vs_scorecard_6_p": round(
            float(stats.fisher_exact([[et_s + cl_s + br_s, 18 - (et_s + cl_s + br_s)], [so_s, 6 - so_s]])[1]), 6
        ),
        "fisher_unhinted_row_error_arms_12_vs_scorecard_6_p": round(
            float(stats.fisher_exact([[et_s + cl_s, 12 - (et_s + cl_s)], [so_s, 6 - so_s]])[1]), 6
        ),
        "candidate_level_fisher_ces_agent_lens_vs_scorecard_p": round(
            float(stats.fisher_exact([[cl_c, 18 - cl_c], [so_c, 18 - so_c]])[1]), 6
        ),
        "candidate_level_fisher_ces_lens_arms_36_vs_no_lens_36_p": round(
            float(stats.fisher_exact([[cl_c + br_c, 36 - (cl_c + br_c)], [so_c + et_c, 36 - (so_c + et_c)]])[1]), 6
        ),
    }

    # Build (K=6, N_ds) correctness matrices for each arm
    arm_mce_mat: dict[str, dict[str, np.ndarray]] = {}
    arm_fin_mat: dict[str, dict[str, np.ndarray]] = {}
    arm_b77_mat: dict[str, dict[str, np.ndarray]] = {}
    for arm in ARMS:
        winners = [s["winner"] for s in summary["arms"][arm]["seeds"]]
        arm_mce_mat[arm] = {ds: np.array([load_correct(STATE_DIR / "mce_test" / f"{w}__{ds}.json") for w in winners], dtype=np.float64) for ds in MCE_DATASETS}
        arm_fin_mat[arm] = {"FiNER": np.array([load_correct(STATE_DIR / "finer_test" / f"{w}__FiNER.json") for w in winners], dtype=np.float64)}
        arm_b77_mat[arm] = {"Banking77": np.array([load_correct(STATE_DIR / "b77_test" / f"{w}__Banking77.json") for w in winners], dtype=np.float64)}

    def arm_scores(arm: str, key: str) -> list[float]:
        return [float(s[key]) for s in summary["arms"][arm]["seeds"]]

    # H3 & H6: All key pairwise K=6 seed-level comparisons + two-level nested bootstrap
    pairs = [
        ("ces_agent_lens", "scorecard_only"),
        ("evaltables_only", "scorecard_only"),
        ("ces_agent_lens", "evaltables_only"),
        ("ces_lens_backfill_rule", "ces_agent_lens"),
        ("ces_lens_backfill_rule", "evaltables_only"),
        ("ces_lens_backfill_rule", "scorecard_only"),
    ]
    h3_h6: dict[str, Any] = {}
    for a, b in pairs:
        for suite, skey, mat_map in [
            ("mce_412", "mce_412_macro_percent", arm_mce_mat),
            ("finer_100", "finer_100_percent", arm_fin_mat),
            ("banking77_200", "banking77_200_percent", arm_b77_mat),
        ]:
            key = f"{suite}__{a}_vs_{b}"
            res = exact_two_sample_perm(arm_scores(a, skey), arm_scores(b, skey))
            res.update(two_level_nested_bootstrap(mat_map[a], mat_map[b], paired_seeds=False))
            h3_h6[key] = res

    # Omnibus 4-arm one-way ANOVA & Kruskal-Wallis across the 4 K=6 arms
    omnibus_4arm: dict[str, Any] = {}
    for suite, skey in [
        ("val_130", "val_macro_percent"),
        ("mce_412", "mce_412_macro_percent"),
        ("finer_100", "finer_100_percent"),
        ("banking77_200", "banking77_200_percent"),
    ]:
        groups = [arm_scores(a, skey) for a in ARMS]
        f_res = stats.f_oneway(*groups)
        kw_res = stats.kruskal(*groups)
        omnibus_4arm[suite] = {
            "one_way_anova_F": round(float(f_res.statistic), 3),
            "one_way_anova_p": round(float(f_res.pvalue), 6),
            "kruskal_H": round(float(kw_res.statistic), 3),
            "kruskal_p": round(float(kw_res.pvalue), 6),
        }

    # Also prompt-char comparison: does Agent Lens nudge shorter prompts than evaltables_only or scorecard_only?
    prompt_char_tests = {}
    for a, b in [("ces_agent_lens", "evaltables_only"), ("ces_agent_lens", "scorecard_only"), ("ces_lens_backfill_rule", "ces_agent_lens")]:
        for suite, ckey in [("mce", "mce_mean_prompt_chars"), ("finer", "finer_mean_prompt_chars"), ("banking77", "banking77_mean_prompt_chars")]:
            prompt_char_tests[f"{suite}_chars__{a}_vs_{b}"] = exact_two_sample_perm(arm_scores(a, ckey), arm_scores(b, ckey))

    # H4: Unhinted transfer deficit (all N=18 unhinted winners vs fewshot_all) + per-arm vs fewshot_all
    fa_mce = round(statistics.mean(statistics.mean(base_mce["fewshot_all"][d]) for d in MCE_DATASETS) * 100.0, 2)
    fa_fin = round(statistics.mean(base_fin["fewshot_all"]["FiNER"]) * 100.0, 2)
    fa_b77 = round(statistics.mean(base_b77["fewshot_all"]["Banking77"]) * 100.0, 2)
    fa_mce_mat = {d: np.array([base_mce["fewshot_all"][d]], dtype=np.float64) for d in MCE_DATASETS}
    fa_fin_mat = {"FiNER": np.array([base_fin["fewshot_all"]["FiNER"]], dtype=np.float64)}
    fa_b77_mat = {"Banking77": np.array([base_b77["fewshot_all"]["Banking77"]], dtype=np.float64)}
    h4: dict[str, Any] = {}
    for suite, skey, fa_val, mat_map, fa_mat in [
        ("mce_412", "mce_412_macro_percent", fa_mce, arm_mce_mat, fa_mce_mat),
        ("finer_100", "finer_100_percent", fa_fin, arm_fin_mat, fa_fin_mat),
        ("banking77_200", "banking77_200_percent", fa_b77, arm_b77_mat, fa_b77_mat),
    ]:
        unh_all = [x for arm in UNHINTED_ARMS for x in arm_scores(arm, skey)]
        unh_mat = {d: np.vstack([mat_map[arm][d] for arm in UNHINTED_ARMS]) for d in fa_mat}
        h4[f"{suite}__unhinted_18_vs_fewshot_all"] = {
            **exact_paired_perm(unh_all, [fa_val] * len(unh_all)),
            **two_level_nested_bootstrap(unh_mat, fa_mat, paired_seeds=False),
        }
        for arm in ARMS:
            vals = arm_scores(arm, skey)
            h4[f"{suite}__{arm}_vs_fewshot_all"] = {
                **exact_paired_perm(vals, [fa_val] * len(vals)),
                **two_level_nested_bootstrap(mat_map[arm], fa_mat, paired_seeds=False),
            }

    # H5: Direct causal effect of BudgetBackfillWrapper across all N=18 unhinted winners
    bf_rows = summary["paired_backfill_intervention"]["rows"]
    raw_mce_18 = {ds: np.array([load_correct(STATE_DIR / "mce_test" / f"{r['module']}__{ds}.json") for r in bf_rows], dtype=np.float64) for ds in MCE_DATASETS}
    wr_mce_18 = {ds: np.array([load_correct(STATE_DIR / "mce_test_bfwrap" / f"bfwrap__{r['module']}__{ds}.json") for r in bf_rows], dtype=np.float64) for ds in MCE_DATASETS}
    raw_fin_18 = {"FiNER": np.array([load_correct(STATE_DIR / "finer_test" / f"{r['module']}__FiNER.json") for r in bf_rows], dtype=np.float64)}
    wr_fin_18 = {"FiNER": np.array([load_correct(STATE_DIR / "finer_test_bfwrap" / f"bfwrap__{r['module']}__FiNER.json") for r in bf_rows], dtype=np.float64)}
    raw_b77_18 = {"Banking77": np.array([load_correct(STATE_DIR / "b77_test" / f"{r['module']}__Banking77.json") for r in bf_rows], dtype=np.float64)}
    wr_b77_18 = {"Banking77": np.array([load_correct(STATE_DIR / "b77_test_bfwrap" / f"bfwrap__{r['module']}__Banking77.json") for r in bf_rows], dtype=np.float64)}

    h5 = {
        "mce_412_wrapped_vs_raw_18": {
            **exact_paired_perm([r["wrapped_mce"] for r in bf_rows], [r["raw_mce"] for r in bf_rows]),
            **two_level_nested_bootstrap(wr_mce_18, raw_mce_18, paired_seeds=True),
        },
        "lawbench_100_wrapped_vs_raw_18": exact_paired_perm([r["wrapped_lawbench"] for r in bf_rows], [r["raw_lawbench"] for r in bf_rows]),
        "finer_100_wrapped_vs_raw_18": {
            **exact_paired_perm([r["wrapped_finer"] for r in bf_rows], [r["raw_finer"] for r in bf_rows]),
            **two_level_nested_bootstrap(wr_fin_18, raw_fin_18, paired_seeds=True),
        },
        "banking77_200_wrapped_vs_raw_18": {
            **exact_paired_perm([r["wrapped_banking77"] for r in bf_rows], [r["raw_banking77"] for r in bf_rows]),
            **two_level_nested_bootstrap(wr_b77_18, raw_b77_18, paired_seeds=True),
        },
        "mce_412_wrapped_18_vs_fewshot_all": exact_paired_perm([r["wrapped_mce"] for r in bf_rows], [fa_mce] * len(bf_rows)),
        "finer_100_wrapped_18_vs_fewshot_all": exact_paired_perm([r["wrapped_finer"] for r in bf_rows], [fa_fin] * len(bf_rows)),
        "banking77_200_wrapped_18_vs_fewshot_all": exact_paired_perm([r["wrapped_banking77"] for r in bf_rows], [fa_b77] * len(bf_rows)),
        "per_arm_breakdown": {
            arm: {
                "mce_412": exact_paired_perm(
                    [r["wrapped_mce"] for r in bf_rows if r["arm"] == arm],
                    [r["raw_mce"] for r in bf_rows if r["arm"] == arm],
                ),
                "finer_100": exact_paired_perm(
                    [r["wrapped_finer"] for r in bf_rows if r["arm"] == arm],
                    [r["raw_finer"] for r in bf_rows if r["arm"] == arm],
                ),
                "banking77_200": exact_paired_perm(
                    [r["wrapped_banking77"] for r in bf_rows if r["arm"] == arm],
                    [r["raw_banking77"] for r in bf_rows if r["arm"] == arm],
                ),
            }
            for arm in UNHINTED_ARMS
        },
    }

    # Sensitivity note for FiNER Seed 2 prompt[:32000] truncation bug in ces_lens_backfill_rule
    finer_non_trunc = [s["finer_100_percent"] for s in summary["arms"]["ces_lens_backfill_rule"]["seeds"] if s["seed"] != 2]
    h3_h6["finer_100__ces_lens_backfill_rule_nontrunc5_vs_ces_agent_lens_6"] = exact_two_sample_perm(
        finer_non_trunc, arm_scores("ces_agent_lens", "finer_100_percent")
    )

    # H7a: Variance decomposition & MDE curve
    var_decomp = {
        "mce_412": variance_decomposition_and_mde(arm_mce_mat),
        "finer_100": variance_decomposition_and_mde(arm_fin_mat),
        "banking77_200": variance_decomposition_and_mde(arm_b77_mat),
    }

    # H7b: Voting latency paired statistical test from canonical Part 3 matched-concurrency state JSONs
    voting_stats: dict[str, Any] = {}
    for suite, folder, ds_list in [("mce_412", "mce_test", MCE_DATASETS), ("finer_100", "finer_test", ("FiNER",))]:
        p5_lat, s35_lat, split_mask = [], [], []
        for ds in ds_list:
            jv = PREV_CES_DIR / "state" / folder / f"voting__{ds}.json"
            if jv.exists():
                dv = json.loads(jv.read_text(encoding="utf-8"))
                r_p5 = dv["fewshot_parallel5"]["rows"]
                r_s35 = dv["fewshot_stop3_else5"]["rows"]
                p5_lat.extend(float(r.get("latency_s", r.get("wall_s", 0.0))) for r in r_p5)
                s35_lat.extend(float(r.get("latency_s", r.get("wall_s", 0.0))) for r in r_s35)
                split_mask.extend(int(r.get("calls_used", 5) > 3) for r in r_s35)
        if p5_lat and len(p5_lat) == len(s35_lat):
            rng = np.random.default_rng(20261218)
            a_p5 = np.array(p5_lat)
            a_s35 = np.array(s35_lat)
            sm = np.array(split_mask, dtype=bool)
            n = len(a_p5)
            idx = rng.integers(0, n, size=(10000, n))
            p95_diff = np.percentile(a_s35[idx], 95, axis=1) - np.percentile(a_p5[idx], 95, axis=1)
            obs_p95_diff = float(np.percentile(a_s35, 95) - np.percentile(a_p5, 95))
            w_all = stats.wilcoxon(a_s35, a_p5)
            w_split = stats.wilcoxon(a_s35[sm], a_p5[sm]) if int(sm.sum()) >= 5 else None
            voting_stats[suite] = {
                "n": n,
                "n_split_vote_wave2": int(sm.sum()),
                "p50_parallel5_s": round(float(np.percentile(a_p5, 50)), 2),
                "p50_stop3_else5_s": round(float(np.percentile(a_s35, 50)), 2),
                "p95_parallel5_s": round(float(np.percentile(a_p5, 95)), 2),
                "p95_stop3_else5_s": round(float(np.percentile(a_s35, 95)), 2),
                "p95_diff_s": round(obs_p95_diff, 2),
                "p95_diff_ci95_s": [round(float(np.percentile(p95_diff, 2.5)), 2), round(float(np.percentile(p95_diff, 97.5)), 2)],
                "p95_bootstrap_p": round(float(2.0 * min(np.mean(p95_diff <= 0), np.mean(p95_diff >= 0))), 6),
                "wilcoxon_all_items_p": round(float(w_all.pvalue), 6),
                "wilcoxon_split_wave2_items_p": round(float(w_split.pvalue), 6) if w_split is not None else None,
            }

    # H7c: Mechanistic GoldIn decomposition across baselines + all 24 winners + 18 wrapped modules
    mod_list: list[tuple[str, Any, dict[str, pathlib.Path]]] = [
        (
            "fewshot_5",
            rcms.FewShot5,
            {
                "LawBench": STATE_DIR / "mce_test" / "fewshot_5__LawBench.json",
                "FiNER": STATE_DIR / "finer_test" / "fewshot_5__FiNER.json",
                "Banking77": STATE_DIR / "b77_test" / "fewshot_5__Banking77.json",
            },
        ),
        (
            "fewshot_all",
            FewShotAll,
            {
                "LawBench": STATE_DIR / "mce_test" / "fewshot_all__LawBench.json",
                "FiNER": STATE_DIR / "finer_test" / "fewshot_all__FiNER.json",
                "Banking77": STATE_DIR / "b77_test" / "fewshot_all__Banking77.json",
            },
        ),
    ]
    for arm in ARMS:
        for s in summary["arms"][arm]["seeds"]:
            w = s["winner"]
            py_p = HERE / "candidates" / f"{w}.py"
            if not py_p.exists():
                py_p = STATE_DIR / "trajectories" / f"{arm}_seed{s['seed']}" / "candidates" / f"{w}.py"
            mod_list.append(
                (
                    f"{arm}__s{s['seed']}",
                    py_p,
                    {
                        "LawBench": STATE_DIR / "mce_test" / f"{w}__LawBench.json",
                        "FiNER": STATE_DIR / "finer_test" / f"{w}__FiNER.json",
                        "Banking77": STATE_DIR / "b77_test" / f"{w}__Banking77.json",
                    },
                )
            )
            if arm in UNHINTED_ARMS:
                wcls = rcms.load_candidate_class(w, py_p.read_text(encoding="utf-8"))
                bf_cls = phd_run.make_backfill_wrapper_class(wcls, max_injected_chars=29850)
                mod_list.append(
                    (
                        f"bfwrap__{arm}__s{s['seed']}",
                        bf_cls,
                        {
                            "LawBench": STATE_DIR / "mce_test_bfwrap" / f"bfwrap__{w}__LawBench.json",
                            "FiNER": STATE_DIR / "finer_test_bfwrap" / f"bfwrap__{w}__FiNER.json",
                            "Banking77": STATE_DIR / "b77_test_bfwrap" / f"bfwrap__{w}__Banking77.json",
                        },
                    )
                )

    gold_in = compute_gold_in_decomposition(
        {k: train_by_ds[k] for k in ("LawBench", "FiNER", "Banking77")},
        {k: test_by_ds[k] for k in ("LawBench", "FiNER", "Banking77")},
        mod_list,
    )

    # Primary pre-registered hypothesis family for Holm-Bonferroni FWER control
    primary_pvals = {
        "H1_mce_fewshot_all_vs_5": h1["mce_fewshot_all_vs_fewshot_5"]["stratified_perm_p"],
        "H1_finer_fewshot_all_vs_5": h1["finer_fewshot_all_vs_fewshot_5"]["exact_mcnemar_p"],
        "H1_b77_fewshot_all_vs_5": h1["b77_fewshot_all_vs_fewshot_5"]["exact_mcnemar_p"],
        "H2_r1_tokenizer_row_errors_vs_scorecard": h2["fisher_unhinted_row_error_arms_12_vs_scorecard_6_p"],
        "H3_mce_ces_lens_vs_scorecard": h3_h6["mce_412__ces_agent_lens_vs_scorecard_only"]["exact_perm_p"],
        "H3_mce_evaltables_vs_scorecard": h3_h6["mce_412__evaltables_only_vs_scorecard_only"]["exact_perm_p"],
        "H4_finer_unhinted18_vs_fewshot_all": h4["finer_100__unhinted_18_vs_fewshot_all"]["exact_perm_p"],
        "H4_b77_unhinted18_vs_fewshot_all": h4["banking77_200__unhinted_18_vs_fewshot_all"]["exact_perm_p"],
        "H5_mce_backfill_wrapper_18": h5["mce_412_wrapped_vs_raw_18"]["exact_perm_p"],
        "H5_finer_backfill_wrapper_18": h5["finer_100_wrapped_vs_raw_18"]["exact_perm_p"],
        "H5_b77_backfill_wrapper_18": h5["banking77_200_wrapped_vs_raw_18"]["exact_perm_p"],
        "H6_mce_rule_vs_unhinted_ces": h3_h6["mce_412__ces_lens_backfill_rule_vs_ces_agent_lens"]["exact_perm_p"],
        "H6_finer_rule_vs_unhinted_ces": h3_h6["finer_100__ces_lens_backfill_rule_vs_ces_agent_lens"]["exact_perm_p"],
        "H6_b77_rule_vs_unhinted_ces": h3_h6["banking77_200__ces_lens_backfill_rule_vs_ces_agent_lens"]["exact_perm_p"],
    }
    holm_adj = holm_bonferroni(primary_pvals)

    out = {
        "schema": "mh-phd-statistics-20261218-v1",
        "contract_sha256": summary["contract_sha256"],
        "H1_context_budget": h1,
        "H2_round1_tokenization": h2,
        "H3_H6_pairwise_k6_arms": h3_h6,
        "omnibus_4arm_tests": omnibus_4arm,
        "prompt_char_comparisons": prompt_char_tests,
        "H4_unhinted_vs_fewshot_all": h4,
        "H5_paired_backfill_wrapper": h5,
        "H7_variance_decomposition_and_mde": var_decomp,
        "H7_voting_latency_tests": voting_stats,
        "H7_gold_in_decomposition": gold_in,
        "primary_family_raw_p": primary_pvals,
        "primary_family_holm_bonferroni_p": holm_adj,
    }
    (RESULTS_DIR / "phd_statistics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== PRIMARY HYPOTHESIS FAMILY (RAW p vs HOLM-BONFERRONI FWER p) ===")
    for k, rp in primary_pvals.items():
        hp = holm_adj[k]
        sig = "***" if hp < 0.001 else ("**" if hp < 0.01 else ("*" if hp < 0.05 else "ns"))
        print(f"  {k:44s}: raw p={rp:.6f} | Holm p={hp:.6f} ({sig})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
