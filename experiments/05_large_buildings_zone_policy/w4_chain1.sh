#!/bin/bash
S=./w2_out/scen/building_0504/fairbanks_1
O=./w4_out
cd .
P=/tmp/sbvenv/bin/python
$P w4_run.py $S v6 1440 $O/c_v6 >> $O/log_chain1.txt 2>&1
$P w4_run.py $S pid 1440 $O/c_pid >> $O/log_chain1.txt 2>&1
$P w4_run.py $S kw:early_hours=3 1440 $O/c_e3 >> $O/log_chain1.txt 2>&1
$P w4_run.py $S kw:early_hours=4 1440 $O/c_e4 >> $O/log_chain1.txt 2>&1
$P w4_run.py $S kw:arrival_lead=1.0 1440 $O/c_lead1 >> $O/log_chain1.txt 2>&1
echo CHAIN1_DONE >> $O/log_chain1.txt
