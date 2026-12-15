P=.venv/bin/python
$P experiments/train_mnist.py --model B --w_scale 1.0 --agg mean --epochs 10
$P experiments/train_mnist.py --model D --w_scale 1.0 --agg mean --epochs 10
$P experiments/train_mnist.py --model B --w_scale 1.0 --agg mean --norm none --epochs 10
$P experiments/train_mnist.py --model D --w_scale 1.0 --agg mean --norm none --epochs 10
echo STAGE5E_DONE
