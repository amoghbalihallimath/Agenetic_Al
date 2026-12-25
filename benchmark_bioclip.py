"""Optional BioCLIP benchmark script (requires: pip install open_clip_torch + network).

Compares BioCLIP (imageomics/bioclip) zero-shot text + negative-prompt OOD gate
on the exact same held-out test split (n=323) and external real_test/ (n=30).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate_real_test import collect_real_test_images
from experiment_zeroshot_ood import NEGATIVE_PROMPTS, PROMPT_NAME_MAP, TEMPLATES, eval_real, macro_f1

REPO_ROOT = Path(__file__).resolve().parent
SPLIT_JSON = REPO_ROOT / "data" / "clean_split.json"
SPECIES_JSON = REPO_ROOT / "species.json"
REPORTS_DIR = REPO_ROOT / "reports"


def main() -> None:
    if importlib.util.find_spec("open_clip") is None:
        print("BioCLIP benchmark skipped: install open_clip_torch first:")
        print("  pip install open_clip_torch")
        return

    import open_clip
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading BioCLIP (hf-hub:imageomics/bioclip) on {device}...")
    model, _, preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
    tokenizer = open_clip.get_tokenizer("hf-hub:imageomics/bioclip")
    model.to(device).eval()

    with open(SPECIES_JSON, "r", encoding="utf-8") as f:
        species_list = json.load(f)
    classes = sorted(s["name"] for s in species_list)
    meta = {s["name"]: s for s in species_list}

    pos_vecs = []
    for cls in classes:
        display = PROMPT_NAME_MAP.get(cls, cls.lower())
        sci = meta[cls].get("scientific_name", "")
        if cls == "Red Mullet" and sci == "Mullus surmuletus":
            sci = "Mullus barbatus"
        prompts = [t.format(name=display, sci=sci) for t in TEMPLATES]
        toks = tokenizer(prompts).to(device)
        with torch.no_grad():
            tf = model.encode_text(toks)
            tf = tf / tf.norm(dim=-1, keepdim=True)
            proto = tf.mean(dim=0)
            proto = proto / proto.norm()
        pos_vecs.append(proto.cpu().numpy().astype(np.float32))
    pos_txt = np.vstack(pos_vecs)

    with torch.no_grad():
        nf = model.encode_text(tokenizer(NEGATIVE_PROMPTS).to(device))
        nf = nf / nf.norm(dim=-1, keepdim=True)
    neg_txt = nf.cpu().numpy().astype(np.float32)

    def encode_paths(paths: list[Path]) -> np.ndarray:
        out = []
        for p in paths:
            with Image.open(p) as img:
                t = preprocess(img.convert("RGB")).unsqueeze(0).to(device)
            with torch.no_grad():
                f = model.encode_image(t)
                f = f / f.norm(dim=-1, keepdim=True)
            out.append(f.cpu().numpy().reshape(-1).astype(np.float32))
        return np.vstack(out).astype(np.float32)

    with open(SPLIT_JSON, "r", encoding="utf-8") as f:
        test_items = json.load(f)["splits"]["test"]
    test_emb = encode_paths([REPO_ROOT / x["rel_path"] for x in test_items])
    test_labels = [x["label"] for x in test_items]

    real_items = collect_real_test_images()
    real_emb = encode_paths([x["path"] for x in real_items])

    def predict(embs: np.ndarray) -> list[str]:
        ps = embs @ pos_txt.T
        ns = embs @ neg_txt.T
        return [classes[int(ps[i].argmax())] if ps[i].max() > ns[i].max() else "Unknown Species" for i in range(len(embs))]

    tp = predict(test_emb)
    id_acc = sum(1 for t, p in zip(test_labels, tp) if t == p) / len(test_labels)
    id_f1 = macro_f1(test_labels, tp, classes)
    real_res = eval_real(predict(real_emb), real_items)

    report = {
        "model": "BioCLIP (hf-hub:imageomics/bioclip) zero-shot + negative-prompt OOD gate",
        "id_test_acc": round(id_acc, 4),
        "id_test_macro_f1": round(id_f1, 4),
        **real_res,
    }
    print(json.dumps(report, indent=2))
    out_path = REPORTS_DIR / "bioclip_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved {out_path.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
