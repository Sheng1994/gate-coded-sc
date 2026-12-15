P=.venv/bin/python
for lv in 0.0003 0.001 0.003 0.01; do
  $P experiments/train_mnist.py --model D --lambda_var $lv --epochs 10
done
echo VARPEN_TRAIN_DONE
