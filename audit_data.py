"""Audit species_vectors.pkl, species.json, and dataset folders on disk."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
PKL_PATH = REPO_ROOT / "species_vectors.pkl"
SPECIES_JSON_PATH = REPO_ROOT / "species.json"
FISH_DATASET_DIR = REPO_ROOT / "data" / "Fish_Dataset" / "Fish_Dataset"
NA_FISH_DATASET_DIR = REPO_ROOT / "data" / "NA_Fish_Dataset"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp"}


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def rel_folder_from_path(raw_path: str) -> str:
    """Return the parent directory relative to Fish_Dataset\\Fish_Dataset."""
    norm = raw_path.replace("/", "\\")
    marker = "data\\Fish_Dataset\\Fish_Dataset\\"
    idx = norm.lower().find(marker.lower())
    if idx != -1:
        sub = norm[idx + len(marker) :]
        parts = sub.split("\\")
        return "\\".join(parts[:-1]) if len(parts) > 1 else "."
    return os.path.dirname(norm)


def is_gt_folder(folder: str) -> bool:
    return any(part.endswith(" GT") for part in folder.split("\\"))


def is_split_folder(folder: str) -> str | None:
    parts_lower = [p.lower() for p in folder.split("\\")]
    for p in parts_lower:
        if p in {"train", "val", "valid", "validation", "test"}:
            return p
    return None


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_pickle() -> dict:
    print(f"Loading {PKL_PATH.name} ({PKL_PATH.stat().st_size / (1024 * 1024):.1f} MB)...")
    with open(PKL_PATH, "rb") as f:
        data = pickle.load(f)

    print(f"\n=== 1. TOP-LEVEL KEYS IN species_vectors.pkl ({len(data)}) ===")
    total_entries = 0
    all_vectors = []
    all_meta = []
    folder_counts: Counter[str] = Counter()
    gt_count = 0
    split_counts: Counter[str] = Counter()
    path_counts: Counter[str] = Counter()
    existing_on_disk = 0
    missing_on_disk = 0
    remapped_exists = 0

    for key in sorted(data.keys()):
        items = data[key]
        total_entries += len(items)
        key_gt = 0
        key_splits: Counter[str] = Counter()
        for item in items:
            raw_path = item["img_path"]
            vec = np.asarray(item["vector"], dtype=np.float32).reshape(-1)
            folder = rel_folder_from_path(raw_path)
            folder_counts[folder] += 1
            path_counts[raw_path] += 1

            gt = is_gt_folder(folder)
            if gt:
                gt_count += 1
                key_gt += 1

            sp = is_split_folder(folder)
            if sp:
                split_counts[sp] += 1
                key_splits[sp] += 1

            if os.path.exists(raw_path):
                existing_on_disk += 1
            else:
                missing_on_disk += 1
                # Check if replacing old root with current repo root finds the file
                norm = raw_path.replace("/", "\\")
                marker = "data\\Fish_Dataset\\Fish_Dataset\\"
                idx = norm.lower().find(marker.lower())
                if idx != -1:
                    candidate = REPO_ROOT / norm[idx:].replace("\\", "/")
                    if candidate.exists():
                        remapped_exists += 1

            all_vectors.append(vec)
            all_meta.append((key, folder, raw_path, gt, sp))

        split_str = ", ".join(f"{k}={v}" for k, v in sorted(key_splits.items())) if key_splits else "-"
        print(f"  {key:<22} total={len(items):>5}  GT_masks={key_gt:>4}  split_subfolders=[{split_str}]")

    print(f"\nTotal entries in pickle: {total_entries}")
    print(f"Total GT mask entries:   {gt_count} ({100.0 * gt_count / total_entries:.1f}%)")
    print(f"Non-GT entries:          {total_entries - gt_count}")
    print(f"Split subfolder entries: {dict(sorted(split_counts.items()))}")
    print(f"Stored paths exist as-is: {existing_on_disk} | missing: {missing_on_disk} | found when remapped to current repo: {remapped_exists}")

    print(f"\n=== 2. SOURCE FOLDER BREAKDOWN ({len(folder_counts)} folders) ===")
    for folder, count in sorted(folder_counts.items()):
        flags = []
        if is_gt_folder(folder):
            flags.append("MASK/GT")
        sp = is_split_folder(folder)
        if sp:
            flags.append(f"SPLIT:{sp}")
        flag_str = f"  [{', '.join(flags)}]" if flags else ""
        print(f"  {count:>5}  {folder}{flag_str}")

    dup_paths = {p: c for p, c in path_counts.items() if c > 1}
    print(f"\n=== 3. DUPLICATE & NEAR-DUPLICATE EMBEDDINGS ===")
    print(f"Duplicate exact img_path strings in pickle: {len(dup_paths)}")

    mat = np.vstack(all_vectors)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat_norm = mat / norms

    # Exact duplicate vectors (float32 bytes)
    vec_hashes: defaultdict[bytes, list[int]] = defaultdict(list)
    for i in range(mat_norm.shape[0]):
        vec_hashes[mat[i].tobytes()].append(i)
    exact_dup_groups = [idxs for idxs in vec_hashes.values() if len(idxs) > 1]
    exact_dup_extra = sum(len(g) - 1 for g in exact_dup_groups)
    print(f"Exact duplicate vector groups: {len(exact_dup_groups)} (extra copies: {exact_dup_extra})")
    for g in exact_dup_groups[:5]:
        print("  e.g. group:", [(all_meta[i][1], os.path.basename(all_meta[i][2])) for i in g[:4]])

    # Near-duplicates via cosine similarity (chunked to keep memory low)
    n = mat_norm.shape[0]
    chunk = 500
    pairs_99 = 0
    pairs_98 = 0
    cross_folder_99 = 0
    cross_folder_98 = 0
    cross_key_99 = 0
    cross_key_98 = 0
    non_gt_with_near_dup_99 = set()
    non_gt_with_near_dup_98 = set()
    sample_cross_folder = []

    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        sims = mat_norm[start:end] @ mat_norm.T
        for local_i in range(end - start):
            i = start + local_i
            row = sims[local_i]
            # Upper triangle only (j > i)
            js_98 = np.where(row[i + 1 :] >= 0.98)[0] + (i + 1)
            if len(js_98) == 0:
                continue
            for j in js_98:
                s = float(row[j])
                pairs_98 += 1
                same_folder = all_meta[i][1] == all_meta[j][1]
                same_key = all_meta[i][0] == all_meta[j][0]
                if not same_folder:
                    cross_folder_98 += 1
                if not same_key:
                    cross_key_98 += 1
                if not all_meta[i][3] and not all_meta[j][3]:
                    non_gt_with_near_dup_98.add(i)
                    non_gt_with_near_dup_98.add(int(j))
                if s >= 0.99:
                    pairs_99 += 1
                    if not same_folder:
                        cross_folder_99 += 1
                        if len(sample_cross_folder) < 10 and not (all_meta[i][3] or all_meta[j][3]):
                            sample_cross_folder.append(
                                (round(s, 4), all_meta[i][1], os.path.basename(all_meta[i][2]), all_meta[j][1], os.path.basename(all_meta[j][2]))
                            )
                    if not same_key:
                        cross_key_99 += 1
                    if not all_meta[i][3] and not all_meta[j][3]:
                        non_gt_with_near_dup_99.add(i)
                        non_gt_with_near_dup_99.add(int(j))

    print(f"Near-duplicate vector pairs (cos >= 0.99): {pairs_99} (cross-folder: {cross_folder_99}, cross-key: {cross_key_99})")
    print(f"Near-duplicate vector pairs (cos >= 0.98): {pairs_98} (cross-folder: {cross_folder_98}, cross-key: {cross_key_98})")
    print(f"Non-GT entries involved in cos >= 0.99 pairs: {len(non_gt_with_near_dup_99)}")
    print(f"Non-GT entries involved in cos >= 0.98 pairs: {len(non_gt_with_near_dup_98)}")
    if sample_cross_folder:
        print("Sample non-GT cross-folder near-duplicates (cos >= 0.99):")
        for s, f1, n1, f2, n2 in sample_cross_folder:
            print(f"  cos={s:.4f}  {f1}\\{n1}  <->  {f2}\\{n2}")

    return {"keys": list(data.keys()), "folder_counts": folder_counts}


def audit_disk_and_species(pkl_info: dict) -> None:
    print(f"\n=== 4. SPECIES.JSON COVERAGE CHECK ===")
    with open(SPECIES_JSON_PATH, "r", encoding="utf-8") as f:
        species_list = json.load(f)
    print(f"Entries in species.json: {len(species_list)}")

    # Count images on disk by leaf folder under Fish_Dataset\Fish_Dataset
    fish_images_by_rel_folder: Counter[str] = Counter()
    fish_non_gt_hashes: defaultdict[str, list[str]] = defaultdict(list)
    if FISH_DATASET_DIR.exists():
        for root, _, files in os.walk(FISH_DATASET_DIR):
            rel = os.path.relpath(root, FISH_DATASET_DIR)
            if rel == ".":
                continue
            gt = is_gt_folder(rel)
            for fname in files:
                p = Path(root) / fname
                if is_image(p):
                    fish_images_by_rel_folder[rel] += 1
                    if not gt:
                        fish_non_gt_hashes[md5_file(p)].append(f"{rel}\\{fname}")

    na_counts: Counter[str] = Counter()
    if NA_FISH_DATASET_DIR.exists():
        for d in sorted(NA_FISH_DATASET_DIR.iterdir()):
            if d.is_dir():
                na_counts[d.name] = sum(1 for p in d.rglob("*") if is_image(p))

    def count_in_counter(name: str, counter: Counter[str], exclude_gt: bool = True) -> int:
        total = 0
        target = name.lower()
        for folder, cnt in counter.items():
            if exclude_gt and is_gt_folder(folder):
                continue
            parts = [p.lower() for p in folder.split("\\")]
            if target in parts:
                total += cnt
        return total

    print(f"\n  {'Species (species.json)':<25} {'PKL non-GT':>10} {'Disk Fish(non-GT)':>18} {'Disk NA_Fish':>13} {'Status'}")
    print("  " + "-" * 80)
    for entry in species_list:
        name = entry["name"]
        pkl_cnt = count_in_counter(name, pkl_info["folder_counts"], exclude_gt=True)
        disk_fish_cnt = count_in_counter(name, fish_images_by_rel_folder, exclude_gt=True)
        # Also match slight naming differences in NA_Fish_Dataset (e.g. Gilt Head Bream vs Gilt-Head Bream, Horse vs Hourse)
        na_cnt = na_counts.get(name, 0)
        if na_cnt == 0:
            for k, v in na_counts.items():
                if k.lower().replace("-", " ") == name.lower().replace("-", " "):
                    na_cnt = v
                    break
                if name.lower() == "hourse mackerel" and k.lower() == "horse mackerel":
                    na_cnt = v
                    break
        status = "OK" if pkl_cnt > 0 else "MISSING IN PKL"
        if pkl_cnt == 0 and na_cnt > 0:
            status += " (exists in NA_Fish_Dataset)"
        print(f"  {name:<25} {pkl_cnt:>10} {disk_fish_cnt:>18} {na_cnt:>13}   {status}")

    # File-level exact MD5 duplicates in non-GT Fish_Dataset images
    dup_groups = [paths for paths in fish_non_gt_hashes.values() if len(paths) > 1]
    extra_dups = sum(len(g) - 1 for g in dup_groups)
    cross_folder_md5 = [g for g in dup_groups if len({os.path.dirname(p) for p in g}) > 1]
    print(f"\n=== 5. EXACT FILE DUPLICATES ON DISK (non-GT Fish_Dataset) ===")
    print(f"Total non-GT image files hashed: {sum(len(v) for v in fish_non_gt_hashes.values())}")
    print(f"Exact MD5 duplicate groups: {len(dup_groups)} (extra copies: {extra_dups})")
    print(f"Exact MD5 duplicate groups crossing folders: {len(cross_folder_md5)}")
    for g in cross_folder_md5[:10]:
        print(f"  {len(g)}x:", g[:4])


if __name__ == "__main__":
    info = audit_pickle()
    audit_disk_and_species(info)
