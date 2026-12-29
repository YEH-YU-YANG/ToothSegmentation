#!/usr/bin/env bash

# 當任何指令回傳非 0 值（錯誤）時，立即停止腳本
set -e


# --- 1. 全域設定區 (Global Configuration) ---
EXP_NAME="${EXP_NAME:-UNet_baseline}"
ALPHA="${ALPHA:-0.4}"

# 專案根目錄與資料根目錄（自動由腳本位置推導，亦可透過環境變數覆寫）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
DATA_ROOT="${TOOTHSEG_DATA_DIR:-${DATA_ROOT:-${PROJECT_ROOT}/data}}"
SPLIT_JSON="${SPLIT_JSON:-}"
FOLDS="${FOLDS:-1 2 3 4}"

export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

echo "========================================"
echo "      Starting Batch Inference          "
echo "      Experiment: $EXP_NAME             "
echo "      Project Root: $PROJECT_ROOT       "
echo "      Data Root: $DATA_ROOT             "
echo "========================================"

cd "$PROJECT_ROOT"

# 輔助函式：取得指定 FOLD 的病例清單
# 優先順序：
#   1) 環境變數 FOLD_<N>_CASES（以空白分隔，例如 FOLD_1_CASES="case_01 case_02"）
#   2) SPLIT_JSON（例如 splits/bone_tooth_mask.json）
#   3) 環境變數 CASE_LIST（僅於單一指定 fold 或 FOLD=1 時執行）或自動掃描 DATA_ROOT 下含 dcm_to_png/ 的子資料夾
resolve_fold_cases() {
	local fold="$1"
	local fold_var="FOLD_${fold}_CASES"
	local fold_cases="${!fold_var:-}"

	if [ -n "$fold_cases" ]; then
		read -r -a PATIENT_LIST <<< "$fold_cases"
		return 0
	fi

	if [ -n "$SPLIT_JSON" ] && [ -f "$SPLIT_JSON" ]; then
		local py_bin
		py_bin="$(command -v python || command -v python3)"
		mapfile -t PATIENT_LIST < <("$py_bin" - "$SPLIT_JSON" "$fold" <<'PY'
import json, sys
split_path, fold_key = sys.argv[1], sys.argv[2]
with open(split_path, "r", encoding="utf-8") as f:
    data = json.load(f)
fold_entry = data.get(fold_key, {})
if isinstance(fold_entry, dict):
    for cases in fold_entry.values():
        for c in cases:
            print(c)
elif isinstance(fold_entry, list):
    for c in fold_entry:
        print(c)
PY
)
		return 0
	fi

	if [ -n "${CASE_LIST:-}" ]; then
		if [ "$fold" = "${DEFAULT_FOLD:-1}" ]; then
			read -r -a PATIENT_LIST <<< "$CASE_LIST"
		else
			PATIENT_LIST=()
		fi
		return 0
	fi

	# 未指定分折清單時，預設於第一個 fold 自動掃描 DATA_ROOT/<case_id>/dcm_to_png
	PATIENT_LIST=()
	if [ "$fold" = "${DEFAULT_FOLD:-1}" ] && [ -d "$DATA_ROOT" ]; then
		for d in "$DATA_ROOT"/*; do
			if [ -d "$d/dcm_to_png" ]; then
				PATIENT_LIST+=("$(basename "$d")")
			fi
		done
	fi
}

# --- 2. Fold 迴圈 ---
for FOLD in $FOLDS; do
	resolve_fold_cases "$FOLD"
	if [ "${#PATIENT_LIST[@]}" -eq 0 ]; then
		echo ""
		echo ">>> Skipping FOLD: $FOLD (no cases configured or discovered)"
		continue
	fi

	echo ""
	echo ">>> Processing FOLD: $FOLD with ${#PATIENT_LIST[@]} patients"
	echo "----------------------------------------"

	# --- 3. 病人迴圈 (Batch Processing Loop) ---
	for PATIENT_ID in "${PATIENT_LIST[@]}"; do

		INPUT_DIR="${DATA_ROOT}/${PATIENT_ID}/dcm_to_png"
		OUTPUT_ROOT="${DATA_ROOT}/${PATIENT_ID}"
		OUTPUT_MASK="${OUTPUT_ROOT}/mask"
		OUTPUT_OVERLAY="${OUTPUT_ROOT}/overlay"

		echo "========================================"
		echo "Processing Patient: $PATIENT_ID (FOLD=$FOLD)"

		if [ ! -d "$INPUT_DIR" ]; then
			echo "Error: Directory not found: $INPUT_DIR"
			echo "Skipping..."
			continue
		fi

		mkdir -p "$OUTPUT_MASK" "$OUTPUT_OVERLAY"

		# (A) 產生 Mask (PNG + Binary NPY + Multi NPY)
		echo "[1/3] Generating Masks & Dual NPYs..."
		python -m ours.inference.inference_mask \
			--exp "$EXP_NAME" \
			--input "$INPUT_DIR" \
			--output "$OUTPUT_MASK" \
			--output_npy "$OUTPUT_ROOT" \
			--fold "$FOLD"

		# (B) 產生 Overlay (PNG)
		echo "[2/3] Generating Overlays..."
		python -m ours.inference.inference_overlay \
			--exp "$EXP_NAME" \
			--input "$INPUT_DIR" \
			--output "$OUTPUT_OVERLAY" \
			--fold "$FOLD" \
			--alpha "$ALPHA"

		# (C) 產生 Origin NPY
		echo "[3/3] Stacking Origin NPY..."
		python -m ours.inference.save_origin_npy \
			--input "$INPUT_DIR" \
			--output "$OUTPUT_ROOT"

		echo "Done: $PATIENT_ID"
		echo "========================================"
	done
done

echo ""
echo "All Folds and Patients Processed Successfully!"
