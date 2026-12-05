#!/bin/bash
T=/tmp/sk_clone/starter-kit/smart_buildings/training_scenarios
O=./w5_out
cd .
P=/tmp/sbvenv/bin/python
run() { # bldg scen steps variant
  tag=$(echo $2_$4); [ -f $O/$tag.json ] && return
  $P w5_run.py $T/$1/$2 $4 $3 $O/$tag.json >> $O/log.txt 2>&1
}
SC="building_train_1:fairbanks_1:2016 building_train_8:fairbanks_8:2016 building_train_2:fairbanks_2:2016 building_train_8:denver_6:1008 building_train_8:atlanta_1:1008 building_train_1:phoenix_5:1008"
for v in v0 zs350; do for s in $SC; do IFS=: read b n k <<< "$s"; run $b $n $k $v; done; done
echo PHASE1_DONE >> $O/log.txt
for v in zs kw350; do for s in $SC; do IFS=: read b n k <<< "$s"; run $b $n $k $v; done; done
echo PHASE2_DONE >> $O/log.txt
