#!/bin/bash
cd .
S=./w2_out/scen; O=./w3_out; P=/tmp/sbvenv/bin/python
$P w3_run.py $S/building_0504/phoenix_5 v6 864 $O/0504_v6.pkl > $O/0504_v6.log 2>&1
$P w3_run.py $S/building_0502/phoenix_5 v6 864 $O/0502_v6.pkl > $O/0502_v6.log 2>&1
$P w3_run.py $S/building_0504/phoenix_5 pid_water 864 $O/0504_pid.pkl > $O/0504_pid.log 2>&1
echo done > $O/queue.done
