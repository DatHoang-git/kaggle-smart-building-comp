#!/bin/bash
S=./w7_out/scen
O=./w7_out
run() { # dir tag steps
  for p in v6 pid_water; do
    o=$O/res_${2}_${p}.json
    [ -f $o ] || /tmp/sbvenv/bin/python ./w7_worker.py $1 $p $3 $o 2>&1 | grep -v -i warn | grep "^res_\|Error\|Trace" 
  done
}
for w in mspcold msphot marine; do
  run $S/building_train_1/$w tr1_$w 2016
  run $S/building_0502/$w 0502_$w 2016
done
echo ALLDONE
