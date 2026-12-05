#!/bin/bash
cd .
P=/tmp/sbvenv/bin/python
O=./w6_out
S2=./w2_out/scen
S6=./w6_out/scen
VC="zs:zs_mass=10,zs_max=6,water_target=350"
VA="zs:zs_mass=10,zs_max=6"
VB="kw:water_target=350"
run() { [ -f $O/$2_$3.npz ] || $P w4_run.py $1 "$4" $5 $O/$2_$3 2>&1 | grep -v -i warn | grep "^$2_\|Error\|Trace" >> $O/log.txt; }
# wait for any running sim to finish
while pgrep -f w4_run.py > /dev/null; do sleep 5; done
run $S2/building_0500/fairbanks_1 c0500fb1728 V0 v6 1728
run $S2/building_0500/fairbanks_1 c0500fb1728 VC "$VC" 1728
run $S6/building_0521/fairbanks_1 b0521fb VA "$VA" 1728
run $S6/building_0521/fairbanks_1 b0521fb VB "$VB" 1728
echo CHAIN2_DONE >> $O/log.txt
