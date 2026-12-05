#!/bin/bash
cd .
O=./w3_out; P=/tmp/sbvenv/bin/python
T=/tmp/sk_clone/starter-kit/smart_buildings/training_scenarios
while [ ! -f $O/queue.done ]; do sleep 5; done
$P w3_run.py $T/building_train_1/phoenix_5 v6 864 $O/tr1_v6.pkl > $O/tr1_v6.log 2>&1
$P w3_run.py $T/building_train_1/phoenix_5 pid_water 864 $O/tr1_pid.pkl > $O/tr1_pid.log 2>&1
echo done > $O/queue2.done
