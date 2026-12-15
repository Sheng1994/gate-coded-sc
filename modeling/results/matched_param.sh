P=.venv/bin/python
# Parameter-matched fixed-c controls: hidden 512 gives ~408k params, the same as a learnable-c h256 model.
for cf in 0.2 0.35; do
  $P experiments/train_mnist.py --model B --c_fixed $cf --hidden 512 --epochs 10
  $P experiments/stream_length.py --ckpt results/mnist_B_h512_s0_cf$cf.pt --model B --c_fixed $cf --hidden 512 --n 500 --out results/pareto
done
echo MATCHED_DONE
