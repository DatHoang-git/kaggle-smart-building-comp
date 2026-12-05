#!/bin/bash
# sequential: one simulation process at a time
cd ./w2_out
S=./w2_out/scen
T=/tmp/sk_clone/starter-kit/smart_buildings/training_scenarios
run() { # dir tag steps
  for p in v6 pid_water; do
    o=./w2_out/res_${2}_${p}.json
    [ -f $o ] || /tmp/sbvenv/bin/python ./w2_worker.py $1 $p $3 $o 2>&1 | grep -v -i warn | grep "^res_\|Error\|Trace" 
  done
}
run $S/building_0502/fairbanks_1 0502_fb 2016
run $S/building_0502/phoenix_5 0502_ph 2016
run $S/building_0504/fairbanks_1 0504_fb 2016
run $S/building_0504/phoenix_5 0504_ph 2016
run $T/building_train_1/fairbanks_1 tr1_fb 2016
run $T/building_train_1/phoenix_5 tr1_ph 2016
run $S/building_0507/fairbanks_1 0507_fb 1008
run $S/building_0507/phoenix_5 0507_ph 1008
run $S/building_0500/fairbanks_1 0500_fb 1008
run $S/building_0500/phoenix_5 0500_ph 1008
run $S/building_train_7/fairbanks_1 tr7_fb 2016
run $S/building_train_7/phoenix_5 tr7_ph 2016
run $S/building_train_5/fairbanks_1 tr5_fb 2016
run $S/building_train_5/phoenix_5 tr5_ph 2016
echo ALLDONE
