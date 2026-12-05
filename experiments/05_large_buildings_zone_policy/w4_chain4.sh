#!/bin/bash
S=./w2_out/scen/building_0504/fairbanks_1
O=./w4_out
cd .
P=/tmp/sbvenv/bin/python
$P w4_run.py $S v6 1728 $O/f_v6 >> $O/log_chain4.txt 2>&1
$P w4_run.py $S zs:zs_mass=10,zs_max=6 1728 $O/f_zs10 >> $O/log_chain4.txt 2>&1
$P w4_run.py $S kw:water_target=350 1728 $O/f_w350 >> $O/log_chain4.txt 2>&1
$P w4_run.py $S zs:zs_mass=10,zs_max=6,water_target=350 1728 $O/f_zs10w350 >> $O/log_chain4.txt 2>&1
echo CHAIN4_DONE >> $O/log_chain4.txt
