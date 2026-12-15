# analysis of results/mnist_F_h256_s0_sub20000.json
params=1423626  final val acc=0.9581

## layer 0  (784->256) c_mode=learn
c histogram [-1..+1]: ▁▁▁▁▁▁▁▁▁▆█▁▁▁▁▁▁▁▁▁
mean c=0.003  mean|c|=0.047  frac c<-0.5=0.000  frac |c|<0.2=0.998  frac c>0.5=0.000
corr(|w|, c) = 0.003   mean|w| where c>0.5: nan   where |c|<0.2: 0.043
per-neuron mean|c|: min=0.038 median=0.047 max=0.056
operator argmax fractions: XNOR=1.000, AND=0.000, OR=0.000, X&~Y=0.000, X|~Y=0.000
frac |w|>0.99 = 0.000

## layer 1  (256->10) c_mode=learn
c histogram [-1..+1]: ▁▁▁▁▁▁▁▁▁█▇▁▁▁▁▁▁▁▁▁
mean c=-0.002  mean|c|=0.045  frac c<-0.5=0.000  frac |c|<0.2=0.997  frac c>0.5=0.000
corr(|w|, c) = 0.046   mean|w| where c>0.5: nan   where |c|<0.2: 0.077
per-neuron mean|c|: min=0.032 median=0.043 max=0.065
operator argmax fractions: XNOR=1.000, AND=0.000, OR=0.000, X&~Y=0.000, X|~Y=0.000
frac |w|>0.99 = 0.000

## headroom mean(1-|x|) per epoch: 0.417, 0.357, 0.380, 0.380, 0.374, 0.369, 0.367, 0.366