# analysis of results/mnist_D_h256_s0_lrt0.02.json
params=407306  final val acc=0.9733

## layer 0  (784->256) c_mode=learn
c histogram [-1..+1]: ▁▁▂▃▃▄▄▄▄▄█▄▄▄▄▃▃▂▁▁
mean c=-0.000  mean|c|=0.321  frac c<-0.5=0.126  frac |c|<0.2=0.360  frac c>0.5=0.125
corr(|w|, c) = 0.002   mean|w| where c>0.5: 0.062   where |c|<0.2: 0.036
per-neuron mean|c|: min=0.271 median=0.322 max=0.358
frac |w|>0.99 = 0.000

## layer 1  (256->10) c_mode=learn
c histogram [-1..+1]: ▁▁▂▄▆▇▇██▆▆█▆▇▆▆▃▁▁▁
mean c=-0.015  mean|c|=0.332  frac c<-0.5=0.118  frac |c|<0.2=0.309  frac c>0.5=0.110
corr(|w|, c) = -0.040   mean|w| where c>0.5: 0.068   where |c|<0.2: 0.072
per-neuron mean|c|: min=0.312 median=0.326 max=0.368
frac |w|>0.99 = 0.000

## headroom mean(1-|x|) per epoch: 0.413, 0.405, 0.402, 0.401, 0.400, 0.399, 0.399, 0.399, 0.399, 0.399