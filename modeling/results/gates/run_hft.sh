P=.venv/bin/python
for s in shr ind mix; do
  $P experiments/train_gates.py --source $s --epochs 10 --hard_ft 3 --init_std 0.3 --lr 0.02
done
$P experiments/train_gates.py --source shr --epochs 10 --hard_ft 3 --init_std 0.3 --lr 0.02 --freeze_first
for s in shr ind mix; do
  $P experiments/stream_length_gates.py --ckpt results/gates/mnist_G${s}_h256_s0_hft3_is0.3_lr0.02.pt --source $s --n 2000 --rngs iid lds lfsr
done
echo HFT_DONE
