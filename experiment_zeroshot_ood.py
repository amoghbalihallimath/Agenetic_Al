"""Step 2: Compare image-only linear probe vs Zero-Shot CLIP vs Hybrid + Negative-Prompt OOD Gate.

Evaluates on BOTH:
  - In-domain held-out test split (n=323)
  - Real external test set data/real_test/ (n=20 in-species, n=10 OOD)

Does NOT tune thresholds on data/real_test/ — uses a principled, parameter-free
OOD rule (max positive-species text similarity > max negative/OOD text similarity).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate_real_test import collect_real_test_images

REPO_ROOT = Path(__file__).resolve().parent
EVAL_CACHE_NPZ = REPO_ROOT / "data" / "eval_features_clip.npz"
LINEAR_NPZ = REPO_ROOT / "data" / "linear_classifier.npz"
CONFIG_JSON = REPO_ROOT / "data" / "model_config.json"
SPECIES_JSON = REPO_ROOT / "species.json"
REPORTS_DIR = REPO_ROOT / "reports"

# Clean display names for CLIP text prompts (preserves exact species.json keys)
PROMPT_NAME_MAP = {
    "Hourse Mackerel": "horse mackerel",
    "Moon_jellyfish": "moon jellyfish",
    "barrel_jellyfish": "barrel jellyfish",
    "blue_jellyfish": "blue jellyfish",
    "compass_jellyfish": "compass jellyfish",
    "lions_mane_jellyfish": "lion's mane jellyfish",
    "mauve_stinger_jellyfish": "mauve stinger jellyfish",
    "octopus": "octopus",
}

TEMPLATES = [
    "a photo of a {name}",
    "an underwater photo of a {name}",
    "a close-up photo of a {name}",
    "a photo of a {name} ({sci})",
]

# Generic, principled OOD prompts (not tailored to specific test images)
NEGATIVE_PROMPTS = [
    # Non-aquatic categories
    "a photo of a land animal",
    "a photo of a mammal",
    "a photo of a bird",
    "a photo of a person or human",
    "a photo of a car or vehicle",
    "a photo of cooked food on a plate",
    "a photo of a building, street, or room",
    "a photo of a plant, tree, or flower",
    "a photo of an everyday household object",
    "a landscape or scenery photo with no fish",
    # Common unlisted aquatic animals
    "a photo of a shark",
    "a photo of a dolphin",
    "a photo of a whale",
    "a photo of a crab or lobster",
    "a photo of a starfish",
    "a photo of a stingray or manta ray",
    "a photo of a seahorse",
    "a photo of a seal or sea lion",
    "a photo of a squid",
    "a photo of a salmon or tuna",
    "a photo of a clownfish or goldfish",
    "a photo of a crocodile or alligator",
    "a photo of a penguin",
    "a photo of a coral reef fish",
]


def encode_text_prototypes(model, species_list: list[dict], device: str = "cpu") -> tuple[list[str], np.ndarray, np.ndarray]:
    import clip
    import torch

    classes = sorted(s["name"] for s in species_list)
    meta = {s["name"]: s for s in species_list}

    pos_vecs = []
    for cls in classes:
        display = PROMPT_NAME_MAP.get(cls, cls.lower())
        sci = meta[cls].get("scientific_name", "")
        # Avoid duplicate scientific name bug between Red Mullet and Striped Red Mullet in text prompts
        if cls == "Red Mullet" and sci == "Mullus surmuletus":
            sci = "Mullus barbatus"
        prompts = [t.format(name=display, sci=sci) for t in TEMPLATES]
        tokens = clip.tokenize(prompts).to(device)
        with torch.no_grad():
            tf = model.encode_text(tokens)
            tf = tf / tf.norm(dim=-1, keepdim=True)
            proto = tf.mean(dim=0)
            proto = proto / proto.norm()
        pos_vecs.append(proto.cpu().numpy().astype(np.float32))

    neg_tokens = clip.tokenize(NEGATIVE_PROMPTS).to(device)
    with torch.no_grad():
        nf = model.encode_text(neg_tokens)
        nf = nf / nf.norm(dim=-1, keepdim=True)
    neg_vecs = nf.cpu().numpy().astype(np.float32)

    return classes, np.vstack(pos_vecs), neg_vecs


def encode_real_test(model, preprocess, items: list[dict], device: str = "cpu") -> np.ndarray:
    import torch

    embs = []
    for it in items:
        with Image.open(it["path"]) as img:
            t = preprocess(img.convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            f = model.encode_image(t)
            f = f / f.norm(dim=-1, keepdim=True)
        embs.append(f.cpu().numpy().reshape(-1).astype(np.float32))
    return np.vstack(embs).astype(np.float32)


def softmax_rows(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def macro_f1(y_true: list[str], y_pred: list[str], classes: list[str]) -> float:
    f1s = []
    for c in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0)
    return float(np.mean(f1s))


def eval_real(preds: list[str], items: list[dict]) -> dict:
    in_c = in_t = ood_fa = ood_t = 0
    for pred, it in zip(preds, items):
        if it["category"] == "in_species":
            in_t += 1
            in_c += int(pred == it["expected"])
        else:
            ood_t += 1
            ood_fa += int(pred != "Unknown Species")
    return {"in_correct": in_c, "in_total": in_t, "ood_false_accept": ood_fa, "ood_total": ood_t}


def main() -> None:
    import clip

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(SPECIES_JSON, "r", encoding="utf-8") as f:
        species_list = json.load(f)

    lin = np.load(LINEAR_NPZ, allow_pickle=True)
    W = lin["weights"].astype(np.float32)
    b = lin["bias"].astype(np.float32)
    T = float(lin["temperature"])
    classes_lin = [str(c) for c in lin["classes"]]

    with open(CONFIG_JSON, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    rej_th = float(cfg["rejection_threshold"])

    cache = np.load(EVAL_CACHE_NPZ, allow_pickle=True)
    test_emb = cache["test_emb"].astype(np.float32)
    test_labels = [str(x) for x in cache["test_labels"]]

    real_items = collect_real_test_images()
    print(f"Loaded {len(real_items)} real external test images.")

    print("Loading CLIP ViT-B/32 to encode text prototypes and real_test images...")
    model, preprocess = clip.load("ViT-B/32", device="cpu")
    model.eval()

    classes_txt, pos_txt, neg_txt = encode_text_prototypes(model, species_list)
    assert classes_txt == classes_lin, "Class ordering mismatch!"
    real_emb = encode_real_test(model, preprocess, real_items)

    def run_all_methods(embs: np.ndarray) -> dict[str, list[str]]:
        # 1. Current image-only linear probe (with prob >= 0.65 rejection)
        lin_logits = (embs @ W + b) / T
        lin_probs = softmax_rows(lin_logits)
        pred_linear = [
            classes_lin[int(lin_probs[i].argmax())] if lin_probs[i].max() >= rej_th else "Unknown Species"
            for i in range(len(embs))
        ]

        # Positive & negative CLIP text similarities
        pos_sim = embs @ pos_txt.T          # (N, 17)
        neg_sim = embs @ neg_txt.T          # (N, len(NEGATIVE_PROMPTS))
        max_pos = pos_sim.max(axis=1)
        max_neg = neg_sim.max(axis=1)
        is_in_domain_gate = max_pos > max_neg

        # 2. Zero-shot CLIP text classifier (no rejection)
        pred_zs_raw = [classes_txt[int(pos_sim[i].argmax())] for i in range(len(embs))]

        # 3. Zero-shot CLIP text classifier + negative-prompt OOD gate
        pred_zs_gated = [
            classes_txt[int(pos_sim[i].argmax())] if is_in_domain_gate[i] else "Unknown Species"
            for i in range(len(embs))
        ]

        # 4. Hybrid: linear probe + scaled zero-shot text similarity (z-score / logit blend) + OOD gate
        # Scale CLIP cosine sim by 100 (standard CLIP logit_scale ~100) then blend 50/50 in probability space
        zs_probs = softmax_rows(pos_sim * 50.0)
        blend_probs = 0.5 * lin_probs + 0.5 * zs_probs
        pred_hybrid_gated = [
            classes_txt[int(blend_probs[i].argmax())] if is_in_domain_gate[i] else "Unknown Species"
            for i in range(len(embs))
        ]

        return {
            "linear_only_p065": pred_linear,
            "zeroshot_raw": pred_zs_raw,
            "zeroshot_gated": pred_zs_gated,
            "hybrid_50_50_gated": pred_hybrid_gated,
            "_max_pos": max_pos.tolist(),
            "_max_neg": max_neg.tolist(),
            "_gate_ok": is_in_domain_gate.tolist(),
        }

    test_out = run_all_methods(test_emb)
    real_out = run_all_methods(real_emb)

    print("\n=== STEP 2 COMPARISON: IN-DOMAIN TEST (n=323) vs REAL EXTERNAL TEST (n=20 in + 10 OOD) ===")
    print(f"  {'Method':<22} {'ID Acc':>8} {'ID MacroF1':>11} {'Real In-Sp':>12} {'Real OOD FA':>12}")
    print("  " + "-" * 70)
    summary = {}
    for name in ["linear_only_p065", "zeroshot_raw", "zeroshot_gated", "hybrid_50_50_gated"]:
        tp = test_out[name]
        id_acc = sum(1 for t, p in zip(test_labels, tp) if t == p) / len(test_labels)
        id_f1 = macro_f1(test_labels, tp, classes_lin)
        r = eval_real(real_out[name], real_items)
        summary[name] = {
            "id_test_acc": round(id_acc, 4),
            "id_test_macro_f1": round(id_f1, 4),
            **r,
        }
        print(
            f"  {name:<22} {id_acc*100:>7.2f}% {id_f1:>11.4f} "
            f"{r['in_correct']:>5}/{r['in_total']:<6} "
            f"{r['ood_false_accept']:>5}/{r['ood_total']:<6}"
        )

    print("\n=== PER-IMAGE REAL TEST DETAILS (zeroshot_gated & hybrid_50_50_gated) ===")
    for i, it in enumerate(real_items):
        p_zs = real_out["zeroshot_gated"][i]
        p_hy = real_out["hybrid_50_50_gated"][i]
        mp = real_out["_max_pos"][i]
        mn = real_out["_max_neg"][i]
        gate = "PASS" if real_out["_gate_ok"][i] else "REJ "
        rel = it["path"].relative_to(REPO_ROOT).as_posix().replace("data/real_test/", "")
        print(f"  [{gate} pos={mp:.3f} neg={mn:.3f}] {rel:<38} exp={it['expected']:<18} zs={p_zs:<18} hy={p_hy}")

    # Save zero-shot text prototypes safely as .npz so the live app can use them!
    np.savez_compressed(
        REPO_ROOT / "data" / "clip_text_prototypes.npz",
        classes=np.array(classes_txt, dtype=object),
        pos_prototypes=pos_txt,
        neg_prototypes=neg_txt,
        neg_prompts=np.array(NEGATIVE_PROMPTS, dtype=object),
    )

    out_path = REPORTS_DIR / "zeroshot_ood_comparison.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved data/clip_text_prototypes.npz and {out_path.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
