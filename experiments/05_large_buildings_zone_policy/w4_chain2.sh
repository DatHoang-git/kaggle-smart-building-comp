#!/bin/bash
S=./w2_out/scen/building_0504/fairbanks_1
O=./w4_out
cd .
P=/tmp/sbvenv/bin/python
until grep -q CHAIN1_DONE $O/log_chain1.txt; do sleep 5; done
$P w4_run.py $S zs:zs_mass=10,zs_max=6 400 $O/t_zs_short >> $O/log_chain2.txt 2>&1
$P w4_run.py $S zs:zs_mass=10,zs_max=6 1440 $O/c_zs10 >> $O/log_chain2.txt 2>&1
$P w4_run.py $S kw:setback_frac=1.0 1440 $O/c_sb1 >> $O/log_chain2.txt 2>&1
$P w4_run.py $S kw:setback_frac=0.5 1440 $O/c_sb05 >> $O/log_chain2.txt 2>&1
$P w4_run.py $S kw:water_target=350 1440 $O/c_w350 >> $O/log_chain2.txt 2>&1
echo CHAIN2_DONE >> $O/log_chain2.txt
