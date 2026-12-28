#!/bin/bash
# Run all interpretability analyses sequentially. Logs are written to logs/.
#
# Usage (from the code/ directory):
#   chmod +x src/interpretability/run_all.sh
#   src/interpretability/run_all.sh
#
# Run in the background so it survives the terminal closing:
#   nohup src/interpretability/run_all.sh &
#
# To run a single step instead:
#   python -m src.interpretability.run_interpretability
#   python -m src.interpretability.run_sanity_checks
#   python -m src.interpretability.run_segmentation_attention
#   python -m src.interpretability.run_region_ablation
#
# Each script loops over ACTIVE_CONFIGS in config.py, so outputs are produced
# for every model/normalisation configuration in a single run.

set -e   # stop the pipeline if any script exits with an error

# Resolve the code/ directory (two levels up from this script) and the python
# interpreter. Override PYTHON to use a specific environment.
WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-python}"
LOGDIR="$WORKDIR/logs"

mkdir -p "$LOGDIR"
cd "$WORKDIR"

echo "Brain age interpretability - full pipeline"
echo "  Started: $(date)"
echo "  Logs   : $LOGDIR"
echo "  Config : src/interpretability/config.py"
echo ""

echo "[$(date '+%H:%M:%S')]  STEP 1/6  run_interpretability.py  (~2-4 h)"
"$PYTHON" -m src.interpretability.run_interpretability \
    2>&1 | tee "$LOGDIR/step1_interpretability.log"

echo "[$(date '+%H:%M:%S')]  STEP 2/6  run_sanity_checks.py  (~30-60 min)"
"$PYTHON" -m src.interpretability.run_sanity_checks \
    2>&1 | tee "$LOGDIR/step2_sanity_checks.log"

echo "[$(date '+%H:%M:%S')]  STEP 3/6  run_segmentation_attention.py  (~3-6 h)"
"$PYTHON" -m src.interpretability.run_segmentation_attention \
    2>&1 | tee "$LOGDIR/step3_segmentation_attention.log"

echo "[$(date '+%H:%M:%S')]  STEP 4/6  run_region_ablation.py  (~45-90 min)"
"$PYTHON" -m src.interpretability.run_region_ablation \
    2>&1 | tee "$LOGDIR/step4_region_ablation.log"

echo "[$(date '+%H:%M:%S')]  STEP 5/6  compute_fill_values.py  (< 5 min)"
"$PYTHON" -m src.interpretability.compute_fill_values \
    2>&1 | tee "$LOGDIR/step5_fill_values.log"

echo "[$(date '+%H:%M:%S')]  STEP 6/6  plot_tissue_intensity_vs_age.py  (~10-30 min)"
"$PYTHON" -m src.interpretability.plot_tissue_intensity_vs_age \
    2>&1 | tee "$LOGDIR/step6_tissue_intensity.log"

echo ""
echo "All steps complete. Finished: $(date)"
echo "Logs in: $LOGDIR"
