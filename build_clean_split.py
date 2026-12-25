"""Build a clean, leak-free reference/validation/test split and reference-only CLIP index.

Does NOT modify any original data files or species_vectors.pkl.
Outputs:
  - data/clean_split.json          (split metadata, relative paths, group IDs, audit stats)
  - data/reference_vectors.npz     (CLIP ViT-B/32 embeddings for reference split only)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent
SPECIES_JSON_PATH = REPO_ROOT / "species.json"
NA_FISH_DIR = REPO_ROOT / "data" / "NA_Fish_Dataset"
FISH_DATASET_DIR = REPO_ROOT / "data" / "Fish_Dataset" / "Fish_Dataset"
DEFAULT_SPLIT_OUT = REPO_ROOT / "data" / "clean_split.json"
DEFAULT_INDEX_OUT = REPO_ROOT / "data" / "reference_vectors.npz"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp"}

# Map NA_Fish_Dataset folder names to exact species.json names
NA_FISH_LABEL_MAP = {
    "Black Sea Sprat": "Black Sea Sprat",
    "Gilt Head Bream": "Gilt-Head Bream",
    "Horse Mackerel": "Hourse Mackerel",
    "Red Mullet": "Red Mullet",
    "Red Sea Bream": "Red Sea Bream",
    "Sea Bass": "Sea Bass",
    "Shrimp": "Shrimp",
    "Striped Red Mullet": "Striped Red Mullet",
    "Trout": "Trout",
}

JELLYFISH_LABELS = {
    "barrel_jellyfish",
    "blue_jellyfish",
    "compass_jellyfish",
    "lions_mane_jellyfish",
    "mauve_stinger_jellyfish",
    "Moon_jellyfish",
}


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def is_gt_path(path: Path) -> bool:
    return any(part.endswith(" GT") for part in path.parts)


def is_aug_filename(path: Path) -> bool:
    return path.name.lower().startswith("aug-")


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash)."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def hamming_dist(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def min_dhash_distance(rec_a: dict, rec_b: dict) -> tuple[int, str]:
    """Compare original and horizontally-flipped dHash."""
    d_orig = hamming_dist(rec_a["dhash"], rec_b["dhash"])
    d_flip = hamming_dist(rec_a["dhash"], rec_b["dhash_hflip"])
    if d_orig <= d_flip:
        return d_orig, "orig"
    return d_flip, "hflip"


def collect_candidates() -> tuple[list[dict], Counter[str]]:
    """Collect candidate image paths from NA_Fish_Dataset (9 fish/crustacean), jellyfish, octopus, Sea Turtle."""
    stats: Counter[str] = Counter()
    records: list[dict] = []

    # 1. All 9 fish/crustacean classes strictly from NA_Fish_Dataset
    for folder_name, label in sorted(NA_FISH_LABEL_MAP.items()):
        folder = NA_FISH_DIR / folder_name
        if not folder.exists():
            raise FileNotFoundError(f"Expected NA_Fish_Dataset folder not found: {folder}")
        for p in sorted(folder.rglob("*")):
            if not is_image(p):
                continue
            stats["raw_na_fish"] += 1
            if is_gt_path(p):
                stats["excluded_gt"] += 1
                continue
            if is_aug_filename(p):
                stats["excluded_aug"] += 1
                continue
            records.append({"path": p, "label": label, "source": "NA_Fish_Dataset"})

    # 2. Jellyfish (6 separate species labels, ignoring old Train_Test_Valid split folders)
    jf_root = FISH_DATASET_DIR / "jellyfish"
    for p in sorted(jf_root.rglob("*")):
        if not is_image(p):
            continue
        stats["raw_jellyfish"] += 1
        if is_gt_path(p):
            stats["excluded_gt"] += 1
            continue
        if is_aug_filename(p):
            stats["excluded_aug"] += 1
            continue
        # Label is the immediate parent directory name
        label = p.parent.name
        if label not in JELLYFISH_LABELS:
            raise ValueError(f"Unexpected jellyfish subfolder label '{label}' for {p}")
        records.append({"path": p, "label": label, "source": "Fish_Dataset/jellyfish"})

    # 3. Octopus (ignoring old train/val/test split folders and merging octopus + animal octopus)
    oct_root = FISH_DATASET_DIR / "octopus"
    for p in sorted(oct_root.rglob("*")):
        if not is_image(p):
            continue
        stats["raw_octopus"] += 1
        if is_gt_path(p):
            stats["excluded_gt"] += 1
            continue
        if is_aug_filename(p):
            stats["excluded_aug"] += 1
            continue
        records.append({"path": p, "label": "octopus", "source": "Fish_Dataset/octopus"})

    # 4. Sea Turtle
    st_root = FISH_DATASET_DIR / "Sea Turtle"
    for p in sorted(st_root.rglob("*")):
        if not is_image(p):
            continue
        stats["raw_sea_turtle"] += 1
        if is_gt_path(p):
            stats["excluded_gt"] += 1
            continue
        if is_aug_filename(p):
            stats["excluded_aug"] += 1
            continue
        records.append({"path": p, "label": "Sea Turtle", "source": "Fish_Dataset/Sea Turtle"})

    return records, stats


def inspect_na_fish(na_records: list[dict]) -> None:
    print("\n=== NA_Fish_Dataset Originality Check ===")
    by_label: dict[str, list[dict]] = defaultdict(list)
    for r in na_records:
        by_label[r["label"]].append(r)

    print(f"  {'Label':<22} {'Count':>5} {'Unique (W,H)':>13} {'Top sizes'}")
    print("  " + "-" * 72)
    for label in sorted(by_label):
        recs = by_label[label]
        sizes = Counter((r["width"], r["height"]) for r in recs)
        top_sizes = ", ".join(f"{w}x{h} ({c})" for (w, h), c in sizes.most_common(3))
        print(f"  {label:<22} {len(recs):>5} {len(sizes):>13}  {top_sizes}")


def dedupe_and_hash(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Compute MD5 + dHash, drop unreadable images and exact MD5 duplicates."""
    seen_md5: dict[str, dict] = {}
    unique_records: list[dict] = []
    exact_dups: list[dict] = []

    for r in records:
        p: Path = r["path"]
        try:
            digest = md5_file(p)
        except Exception as e:
            print(f"  [WARN] Failed to hash {p}: {e}")
            continue

        if digest in seen_md5:
            exact_dups.append({
                "dropped": p.relative_to(REPO_ROOT).as_posix(),
                "dropped_label": r["label"],
                "kept": seen_md5[digest]["rel_path"],
                "kept_label": seen_md5[digest]["label"],
                "md5": digest,
            })
            continue

        try:
            with Image.open(p) as img:
                img_rgb = img.convert("RGB")
                w, h = img_rgb.size
                dh = compute_dhash(img_rgb)
                dh_flip = compute_dhash(img_rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
        except Exception as e:
            print(f"  [WARN] Failed to open image {p}: {e}")
            continue

        rec = {
            "path": p,
            "rel_path": p.relative_to(REPO_ROOT).as_posix(),
            "label": r["label"],
            "source": r["source"],
            "md5": digest,
            "width": w,
            "height": h,
            "dhash": dh,
            "dhash_hflip": dh_flip,
        }
        seen_md5[digest] = rec
        unique_records.append(rec)

    return unique_records, exact_dups


def group_near_duplicates(records: list[dict], threshold: int) -> tuple[dict[str, list[list[dict]]], list[tuple], list[tuple]]:
    """Group near-duplicates within each label using Union-Find on orientation-aware dHash.

    Returns:
      - groups_by_label: label -> list of groups (each group is a list of record dicts)
      - within_pairs: list of (dist, mode, label, rel_a, rel_b) for dist <= threshold + 4
      - cross_class_pairs: list of (dist, mode, label_a, rel_a, label_b, rel_b) for dist <= threshold
    """
    by_label: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_label[r["label"]].append(r)

    groups_by_label: dict[str, list[list[dict]]] = {}
    within_pairs: list[tuple] = []

    for label in sorted(by_label):
        recs = by_label[label]
        n = len(recs)
        uf = UnionFind(n)
        for i in range(n):
            for j in range(i + 1, n):
                d, mode = min_dhash_distance(recs[i], recs[j])
                if d <= threshold + 4:
                    within_pairs.append((d, mode, label, recs[i]["rel_path"], recs[j]["rel_path"]))
                if d <= threshold:
                    uf.union(i, j)

        comp: dict[int, list[dict]] = defaultdict(list)
        for i, rec in enumerate(recs):
            comp[uf.find(i)].append(rec)
        groups_by_label[label] = list(comp.values())

    # Also check cross-class near-duplicates (vectorized per 64-bit hash? Simple loop over sorted labels is fast for ~3.5k imgs)
    cross_class_pairs: list[tuple] = []
    n_all = len(records)
    # Fast numpy XOR popcount table check
    dhash_arr = np.array([r["dhash"] for r in records], dtype=np.uint64)
    dhash_flip_arr = np.array([r["dhash_hflip"] for r in records], dtype=np.uint64)
    labels_arr = [r["label"] for r in records]
    lookup = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    def popcount_matrix(x: np.ndarray) -> np.ndarray:
        b = x.view(np.uint8).reshape(x.shape + (8,))
        return lookup[b].sum(axis=-1)

    chunk = 256
    for start in range(0, n_all, chunk):
        end = min(start + chunk, n_all)
        xor_orig = np.bitwise_xor(dhash_arr[start:end, None], dhash_arr[None, :])
        dist_orig = popcount_matrix(xor_orig)
        xor_flip = np.bitwise_xor(dhash_arr[start:end, None], dhash_flip_arr[None, :])
        dist_flip = popcount_matrix(xor_flip)
        dist_min = np.minimum(dist_orig, dist_flip)
        for li in range(end - start):
            i = start + li
            row = dist_min[li, i + 1 :]
            hits = np.where(row <= threshold)[0]
            for h in hits:
                j = i + 1 + int(h)
                if labels_arr[i] != labels_arr[j]:
                    d = int(row[h])
                    mode = "orig" if int(dist_orig[li, j]) <= int(dist_flip[li, j]) else "hflip"
                    cross_class_pairs.append((d, mode, labels_arr[i], records[i]["rel_path"], labels_arr[j], records[j]["rel_path"]))

    return groups_by_label, within_pairs, cross_class_pairs


def split_groups(
    groups_by_label: dict[str, list[list[dict]]],
    seed: int = 42,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> tuple[dict[str, list[dict]], dict[str, dict[str, int]]]:
    """Deterministically split groups per label into reference / validation / test."""
    rng = random.Random(seed)
    splits: dict[str, list[dict]] = {"reference": [], "validation": [], "test": []}
    summary: dict[str, dict[str, int]] = {}

    for label in sorted(groups_by_label):
        groups = [sorted(g, key=lambda r: r["rel_path"]) for g in groups_by_label[label]]
        groups.sort(key=lambda g: g[0]["rel_path"])
        rng.shuffle(groups)

        n_groups = len(groups)
        n_test = max(1, round(n_groups * test_frac)) if n_groups >= 3 else 0
        n_val = max(1, round(n_groups * val_frac)) if n_groups >= 3 else 0
        if n_test + n_val >= n_groups:
            n_test = 1 if n_groups >= 3 else 0
            n_val = 1 if n_groups >= 3 else 0

        test_groups = groups[:n_test]
        val_groups = groups[n_test : n_test + n_val]
        ref_groups = groups[n_test + n_val :]

        counts = {"groups": n_groups, "reference": 0, "validation": 0, "test": 0}
        for split_name, grp_list in (("reference", ref_groups), ("validation", val_groups), ("test", test_groups)):
            for gid, grp in enumerate(grp_list):
                group_key = f"{label}::{split_name}::{gid}"
                for r in grp:
                    splits[split_name].append({
                        "rel_path": r["rel_path"],
                        "label": r["label"],
                        "source": r["source"],
                        "md5": r["md5"],
                        "dhash": f"{r['dhash']:016x}",
                        "group_id": group_key,
                    })
                    counts[split_name] += 1
        summary[label] = counts

    return splits, summary


def build_reference_index(ref_items: list[dict], out_path: Path) -> None:
    """Encode reference split images with cached CLIP ViT-B/32 and save as .npz."""
    import clip
    import torch

    device = "cpu"
    print(f"\nBuilding reference-only CLIP ViT-B/32 index for {len(ref_items)} images...")
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()

    embeddings = []
    rel_paths = []
    labels = []
    batch_imgs = []
    batch_meta = []
    batch_size = 32

    def flush_batch() -> None:
        if not batch_imgs:
            return
        tensor = torch.stack(batch_imgs).to(device)
        with torch.no_grad():
            feats = model.encode_image(tensor)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        arr = feats.cpu().numpy().astype(np.float32)
        for i, (rp, lbl) in enumerate(batch_meta):
            embeddings.append(arr[i])
            rel_paths.append(rp)
            labels.append(lbl)
        batch_imgs.clear()
        batch_meta.clear()

    for idx, item in enumerate(ref_items, 1):
        full_path = REPO_ROOT / item["rel_path"]
        with Image.open(full_path) as img:
            img_rgb = img.convert("RGB")
            batch_imgs.append(preprocess(img_rgb))
            batch_meta.append((item["rel_path"], item["label"]))
        if len(batch_imgs) >= batch_size:
            flush_batch()
            if idx % 320 == 0 or idx == len(ref_items):
                print(f"  Encoded {idx}/{len(ref_items)} reference images...")

    flush_batch()

    emb_matrix = np.vstack(embeddings).astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        embeddings=emb_matrix,
        rel_paths=np.array(rel_paths, dtype=object),
        labels=np.array(labels, dtype=object),
        model_name=np.array("CLIP ViT-B/32"),
    )
    print(f"Saved reference index to {out_path.relative_to(REPO_ROOT).as_posix()} "
          f"(shape={emb_matrix.shape}, size={out_path.stat().st_size / (1024 * 1024):.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean leak-free split and reference CLIP index.")
    parser.add_argument("--dhash-threshold", type=int, default=2, help="Max dHash Hamming distance (0-64) to group near-duplicates.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split.")
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--skip-index", action="store_true", help="Only inspect and write split JSON, skip CLIP encoding.")
    args = parser.parse_args()

    print("=== Collecting Candidate Files ===")
    candidates, stats = collect_candidates()
    for k, v in sorted(stats.items()):
        print(f"  {k:<20}: {v}")
    print(f"  {'candidates_after_filter':<20}: {len(candidates)}")

    print("\n=== Hashing & Removing Exact MD5 Duplicates ===")
    unique_records, exact_dups = dedupe_and_hash(candidates)
    print(f"  Unique images kept  : {len(unique_records)}")
    print(f"  Exact MD5 dups drop : {len(exact_dups)}")
    cross_label_exact = [d for d in exact_dups if d["dropped_label"] != d["kept_label"]]
    print(f"  Cross-label MD5 dups: {len(cross_label_exact)}")
    for d in cross_label_exact[:5]:
        print(f"    {d['kept_label']}: {d['kept']}  ==  {d['dropped_label']}: {d['dropped']}")

    na_records = [r for r in unique_records if r["source"] == "NA_Fish_Dataset"]
    inspect_na_fish(na_records)

    print(f"\n=== Near-Duplicate Grouping (dHash threshold <= {args.dhash_threshold}/64 bits, orig + hflip) ===")
    groups_by_label, within_pairs, cross_class_pairs = group_near_duplicates(unique_records, args.dhash_threshold)

    # Report pair counts by distance bucket
    dist_counts = Counter(d for d, *_ in within_pairs)
    print("  Within-class pair counts by dHash Hamming distance:")
    for d in range(0, args.dhash_threshold + 5):
        if dist_counts[d]:
            mark = " <-- grouped" if d <= args.dhash_threshold else " (NOT grouped)"
            print(f"    dist={d:>2}: {dist_counts[d]:>5} pairs{mark}")

    # Show concrete examples at/around threshold so user can audit the threshold
    grouped_sorted = sorted([p for p in within_pairs if p[0] <= args.dhash_threshold], key=lambda x: (-x[0], x[2]))
    borderline_not = sorted([p for p in within_pairs if p[0] > args.dhash_threshold], key=lambda x: (x[0], x[2]))
    print(f"\n  Examples GROUPED (highest distance <= {args.dhash_threshold}):")
    for d, mode, lbl, a, b in grouped_sorted[:8]:
        print(f"    d={d:>2} ({mode:<5}) [{lbl}] {a}  <->  {b}")
    print(f"\n  Examples NOT GROUPED (lowest distance > {args.dhash_threshold}):")
    for d, mode, lbl, a, b in borderline_not[:8]:
        print(f"    d={d:>2} ({mode:<5}) [{lbl}] {a}  <->  {b}")

    print(f"\n  Cross-class near-duplicates (d <= {args.dhash_threshold}): {len(cross_class_pairs)}")
    for d, mode, la, a, lb, b in cross_class_pairs[:8]:
        print(f"    d={d:>2} ({mode:<5}) [{la}] {a}  <->  [{lb}] {b}")

    splits, summary = split_groups(groups_by_label, seed=args.seed, val_frac=args.val_frac, test_frac=args.test_frac)

    print(f"\n=== Clean Split Summary (seed={args.seed}, target 70/15/15 by group) ===")
    print(f"  {'Label':<25} {'Total':>6} {'Groups':>7} {'Ref':>6} {'Val':>6} {'Test':>6}")
    print("  " + "-" * 64)
    totals = Counter()
    for label in sorted(summary):
        c = summary[label]
        tot = c["reference"] + c["validation"] + c["test"]
        totals["total"] += tot
        totals["groups"] += c["groups"]
        totals["ref"] += c["reference"]
        totals["val"] += c["validation"]
        totals["test"] += c["test"]
        print(f"  {label:<25} {tot:>6} {c['groups']:>7} {c['reference']:>6} {c['validation']:>6} {c['test']:>6}")
    print("  " + "-" * 64)
    print(f"  {'TOTAL':<25} {totals['total']:>6} {totals['groups']:>7} {totals['ref']:>6} {totals['val']:>6} {totals['test']:>6}")

    # Verify against species.json
    with open(SPECIES_JSON_PATH, "r", encoding="utf-8") as f:
        sp_names = [e["name"] for e in json.load(f)]
    missing = [n for n in sp_names if n not in summary]
    extra = [n for n in summary if n not in sp_names]
    print(f"\n  species.json match: missing={missing}, extra={extra}")

    payload = {
        "seed": args.seed,
        "dhash_threshold": args.dhash_threshold,
        "val_frac": args.val_frac,
        "test_frac": args.test_frac,
        "stats": dict(stats),
        "exact_duplicates_dropped": len(exact_dups),
        "cross_label_exact_duplicates": len(cross_label_exact),
        "cross_class_near_duplicates": len(cross_class_pairs),
        "class_summary": summary,
        "splits": splits,
    }
    DEFAULT_SPLIT_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(DEFAULT_SPLIT_OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved split metadata to {DEFAULT_SPLIT_OUT.relative_to(REPO_ROOT).as_posix()}")

    if not args.skip_index:
        build_reference_index(splits["reference"], DEFAULT_INDEX_OUT)


if __name__ == "__main__":
    main()
