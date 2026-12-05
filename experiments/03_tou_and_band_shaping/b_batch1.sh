P=/tmp/sbvenv/bin/python
S=building_train_1/phoenix_5
cd .
$P b_eval.py $S 2016 base=True
$P b_eval.py $S 2016 ws=6 we=10 depth=1.0
$P b_eval.py $S 2016 ws=6 we=9 depth=1.0
$P b_eval.py $S 2016 ws=7 we=11 depth=1.0
