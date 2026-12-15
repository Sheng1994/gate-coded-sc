P=.venv/bin/python
$P experiments/stream_length.py --ckpt results/mnist_D_h256_s1.pt --model D --n 500 --out results/pareto
for cf in 0.1 0.2 0.35; do
  $P experiments/stream_length.py --ckpt results/mnist_B_h256_s0_cf$cf.pt --model B --c_fixed $cf --n 500 --out results/pareto
done
echo PARETO_EVAL_DONE
