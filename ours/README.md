# 3D CBCT Post-Processing, Jaw Separation & Visualization (`ours/`)

This directory contains downstream 3D processing, occlusal jaw separation, surface mesh generation, and visualization tools built on top of the slice-wise segmentation pipeline.

## Directory Layout

- `dcm_to_png/` — CBCT DICOM series discovery, HU windowing (`[-1000, 4500]`), isotropic resampling (`0.25 mm`), and slice PNG export.
- `inference/` — Batch 2D-to-3D volume inference (`inference_mask.py`, `inference_overlay.py`, `save_origin_npy.py`, `inference.sh`).
- `cbct_to_ios/` — 3D 26-connected component mask cleaning (`cleaning.py`) and automated teeth-only upper/lower jaw separation (`split_jaws_teeth_only.py`).
- `split_jaws_teeth/` — Modular 3D occlusal plane estimation (voxel-weighted 1D K-Means / Z-profile valley) and thickness-seeded EDT watershed splitting (`split_jaws_teeth.py`, `watershed.py`, `split_jaws/`).
- `app/` — Marching Cubes `.vtp` mesh exporter (`process.py`) and Streamlit + PyVista 3D inspection app (`web_app.py`).
- `visualize/` — Synchronized multi-viewport OpenGL 3D volume viewer (`vis_cbct.py`) and linked-view PBR `.stl` mesh viewer (`vis_stl.py`).

## Data Directory Configuration

All scripts resolve the repository root automatically via `Path(__file__).resolve()` and default to `<repo_root>/data`:

```text
data/
└── <case_id>/
    ├── dcm_to_png/          # Exported CBCT slice PNGs
    ├── ios/                 # Optional paired intraoral scans (LowerJawScan.stl, UpperJawScan.stl)
    ├── mask_binary.npy      # Stacked 3D binary segmentation mask
    ├── mask_multi.npy       # Stacked 3D multi-class segmentation mask
    ├── teeth_upper.npy      # Separated upper-jaw 3D mask
    ├── teeth_lower.npy      # Separated lower-jaw 3D mask
    └── vtp/                 # Generated 3D surface meshes (*.vtp)
```

You can override the data root globally via the `TOOTHSEG_DATA_DIR` environment variable (or `--data_root` on supported CLI scripts) without editing any source files:

```bash
export TOOTHSEG_DATA_DIR="/path/to/your/data"
```

## Quick Usage (from Repository Root)

1. **Convert CBCT DICOM series to PNG slices**:
   ```bash
   python ours/dcm_to_png/dcm2png.py --dicom ./data --output ./data --view stl
   ```

2. **Run batch 2D-to-3D volume inference**:
   ```bash
   # Auto-discovers cases with dcm_to_png/ under $TOOTHSEG_DATA_DIR (or ./data),
   # or specify per-fold cases / a split JSON:
   FOLD_1_CASES="case_01 case_02" FOLD_2_CASES="case_03" bash ours/inference/inference.sh
   # Or using a split JSON file:
   SPLIT_JSON="splits/bone_tooth_mask.json" bash ours/inference/inference.sh
   ```

3. **Clean 3D masks & separate upper/lower jaws**:
   ```bash
   python ours/cbct_to_ios/cleaning.py case_01 --min_voxels 5000 --keep_top_k 2
   python ours/cbct_to_ios/split_jaws_teeth_only.py --patient_dir ./data/case_01
   ```

4. **Generate `.vtp` surface meshes & launch 3D viewers**:
   ```bash
   python ours/app/process.py --patient case_01
   streamlit run ours/app/web_app.py --server.port 8051

   # Desktop 3D volume / STL viewers
   python ours/visualize/vis_cbct.py --patient case_01
   python ours/visualize/vis_stl.py --patient case_01
   ```
