#!/bin/zsh
# usage: run_group.sh <group-name> "<tag> <extra flags>" ...   -- 8k-image, 5-epoch probes on the 5k validation split, one after another
cd "$(dirname $0)/../../.."
G=$1; shift
for spec in "$@"; do
  tag=${spec%% *}; extra=${spec#* }; [[ "$extra" == "$tag" ]] && extra=""
  echo "=== $tag  $extra  $(date +%H:%M:%S)"
  ../.venv/bin/python experiments/train_gate_vgg16_cifar.py --subset 8000 --epochs 5 --hard_ft 1 --init_std 2 --lr 0.005 \
      --out results/vgg16/probes --tag $tag ${=extra} 2>&1 | grep -v Warning
done
echo "=== group $G done $(date +%H:%M:%S)"
