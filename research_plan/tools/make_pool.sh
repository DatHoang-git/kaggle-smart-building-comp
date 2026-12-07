#!/usr/bin/env bash
# Build the local validation pools of the plan (section A2), with the official
# generators only. Run from the starter-kit root inside its venv.
#
#   POOL=screen  : 12 generated buildings x the 18 strips the training set never
#                  uses (late-March / August Fairbanks, Minneapolis, ...).
#                  Cross product is large: we keep one strip per (building, station)
#                  by rotating, so 12 x 6 stations = 72 scenarios.
#   POOL=stress  : 6 generated buildings x the coldest / hottest strips
#                  (fairbanks_1/2/3, minneapolis_1/2, phoenix_5/6, singapore_*).
#
# The hidden set is "6 unseen buildings x 5 unseen weather stations": none of the
# shipped stations is in it. Stations outside the kit (Meteostat, CC BY 4.0) are
# the closest proxy; converting them is section A2 step 3 of the plan.
set -euo pipefail
POOL="${POOL:-screen}"
OUT="${OUT:-smart_buildings/pools/$POOL}"
SEED0="${SEED0:-700}"
mkdir -p "$OUT/buildings"

if [[ "$POOL" == "screen" ]]; then
  NB=12
  python -m smart_buildings.run_floor_generator --start-seed "$SEED0" --count "$NB" \
      --output-dir "$OUT/buildings" --no-pdf
  mapfile -t B < <(ls "$OUT/buildings"/*.yaml | sort)
  STATIONS=(fairbanks minneapolis denver atlanta phoenix singapore)
  declare -A UNUSED=(
    [fairbanks]="fairbanks_3 fairbanks_6" [minneapolis]="minneapolis_1 minneapolis_2 minneapolis_3 minneapolis_4 minneapolis_5 minneapolis_6 minneapolis_7 minneapolis_8"
    [denver]="denver_1 denver_4" [atlanta]="atlanta_4 atlanta_7"
    [phoenix]="phoenix_2 phoenix_7" [singapore]="singapore_2 singapore_5")
  i=0
  for b in "${B[@]}"; do
    for st in "${STATIONS[@]}"; do
      read -r -a S <<< "${UNUSED[$st]}"
      w="${S[$(( i % ${#S[@]} ))]}"
      python -m smart_buildings.run_scenario_generator --buildings "$b" --weathers "$w" \
          --output-dir "$OUT/scenarios"
    done
    i=$((i + 1))
  done
elif [[ "$POOL" == "stress" ]]; then
  python -m smart_buildings.run_floor_generator --start-seed "$((SEED0 + 100))" --count 6 \
      --output-dir "$OUT/buildings" --no-pdf
  python -m smart_buildings.run_scenario_generator --buildings "$OUT"/buildings/*.yaml \
      --weathers fairbanks_1 fairbanks_2 fairbanks_3 minneapolis_1 minneapolis_2 phoenix_5 phoenix_6 singapore_5 \
      --output-dir "$OUT/scenarios"
else
  echo "unknown POOL=$POOL" >&2; exit 1
fi
echo "pool written to $OUT"
