# Real-World Test Set (External Source)

This folder is reserved for **out-of-dataset** photos from a different source than `NA_Fish_Dataset` and `Fish_Dataset` (for example, iNaturalist, Wikimedia Commons, or your own phone photos).

**Do not put photos copied from `data/NA_Fish_Dataset` or `data/Fish_Dataset` here.**

## Folder layout

- `in_species/<exact species.json name>/` — real-world photos of any of the 17 listed species (e.g. `in_species/Sea Turtle/`, `in_species/Red Mullet/`).
- `unlisted_aquatic/` — real-world photos of aquatic animals **not** in `species.json` (e.g. shark, clownfish, dolphin, crab, starfish, lobster). Expected prediction: **Unknown Species**.
- `non_aquatic/` — photos of non-aquatic subjects (e.g. dog, car, food plate, plant, person, blank wall). Expected prediction: **Unknown Species**.

## Adding photos

1. Drop `.jpg`, `.jpeg`, `.png`, or `.webp` files into the matching subfolder.
2. Record source URL and license for each photo in `manifest.csv`.
3. Run:
   ```bash
   python evaluate_real_test.py
   ```
   When empty, the script reports honestly that 0 external photos are present and skips scoring rather than inventing metrics.
