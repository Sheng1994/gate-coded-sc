P=.venv/bin/python
$P experiments/train_mnist.py --model D --epochs 10 --seed 1     # re-create the low-|c| control that was overwritten
for cf in 0.1 0.2 0.35 0.6 0.85; do
  $P experiments/train_mnist.py --model B --c_fixed $cf --epochs 10
done
echo PARETO_TRAIN_DONE
