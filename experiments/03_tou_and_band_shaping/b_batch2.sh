P=/tmp/sbvenv/bin/python
S=building_train_8/atlanta_1@2023-01-10
cd .
$P b_eval.py $S 864 base=True
$P b_eval.py $S 864 mode=heat ws=12 we=16 depth=1.0
$P b_eval.py $S 864 mode=heat ws=11 we=15 depth=1.0
$P b_eval.py $S 864 mode=heat ws=12 we=16 depth=0.5
$P b_eval.py $S 864 mode=heat ws=11 we=15 depth=0.5
$P b_eval.py building_train_1/singapore_8 2016 base=True
$P b_eval.py building_train_1/singapore_8 2016 ws=6 we=9 depth=1.0
