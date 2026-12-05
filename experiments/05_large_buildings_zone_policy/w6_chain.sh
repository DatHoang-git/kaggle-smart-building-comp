#!/bin/bash
# sequential: ONE simulation process at a time
cd .
P=/tmp/sbvenv/bin/python
O=./w6_out
S2=./w2_out/scen
S6=./w6_out/scen
VC="zs:zs_mass=10,zs_max=6,water_target=350"
VA="zs:zs_mass=10,zs_max=6"
VB="kw:water_target=350"
run() { # scen tag variantname variantstring steps
  [ -f $O/$2_$3.npz ] || $P w4_run.py $1 "$4" $5 $O/$2_$3 2>&1 | grep -v -i warn | grep "^$2_\|Error\|Trace" >> $O/log.txt
}
for spec in "$S2/building_0502/fairbanks_1 b0502fb 1728" "$S2/building_0507/fairbanks_1 b0507fb 1728" "$S6/building_0521/fairbanks_1 b0521fb 1728"; do
  set -- $spec
  run $1 $2 V0 v6 $3
  run $1 $2 VC "$VC" $3
done
run $S2/building_0502/phoenix_5 b0502ph V0 v6 864
run $S2/building_0502/phoenix_5 b0502ph VC "$VC" 864
run $S2/building_0500/fairbanks_1 b0500fb V0 v6 1008
run $S2/building_0500/fairbanks_1 b0500fb VC "$VC" 1008
for spec in "$S2/building_0502/fairbanks_1 b0502fb 1728" "$S2/building_0507/fairbanks_1 b0507fb 1728" "$S6/building_0521/fairbanks_1 b0521fb 1728"; do
  set -- $spec
  run $1 $2 VA "$VA" $3
  run $1 $2 VB "$VB" $3
done
echo CHAIN_DONE >> $O/log.txt
