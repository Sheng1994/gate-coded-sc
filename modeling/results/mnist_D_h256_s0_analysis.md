# analysis of results/mnist_D_h256_s0.json
params=407306  final val acc=0.9791

## layer 0  (784->256) c_mode=learn
c histogram [-1..+1]: ▁▁▁▁▁▁▁▁▂▇█▂▁▁▁▁▁▁▁▁
mean c=-0.000  mean|c|=0.053  frac c<-0.5=0.000  frac |c|<0.2=0.994  frac c>0.5=0.000
corr(|w|, c) = -0.004   mean|w| where c>0.5: nan   where |c|<0.2: 0.045
per-neuron mean|c|: min=0.045 median=0.053 max=0.062
frac |w|>0.99 = 0.000

## layer 1  (256->10) c_mode=learn
c histogram [-1..+1]: ▁▁▁▁▁▁▁▃▇█▇▆▃▁▁▁▁▁▁▁
mean c=-0.008  mean|c|=0.125  frac c<-0.5=0.000  frac |c|<0.2=0.806  frac c>0.5=0.000
corr(|w|, c) = 0.116   mean|w| where c>0.5: nan   where |c|<0.2: 0.106
per-neuron mean|c|: min=0.092 median=0.130 max=0.147
frac |w|>0.99 = 0.000

## headroom mean(1-|x|) per epoch: 0.397, 0.371, 0.358, 0.348, 0.342, 0.337, 0.334, 0.332, 0.331, 0.331