# FP32 LeNet-5 -> hard CPC LeNet-5, post-training conversion (MNIST test, 10,000 images)

`accuracy` = deploy (clock-by-clock hardware, de Bruijn sequence) where run, else exact integer inference.

| | Method | Calib. images | Labels | Grad. steps / layer | mapped-soft | hard | hard-q | exact | deploy | exact vs deploy mismatches |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| A | FP32 teacher | - | - | - |  |  |  |  | 99.13 |  |
| B0 | nearest, s = 1 | 0 | No | 0 |  | 9.80 | 9.80 | 9.80 | 9.80 | 0 / 130,260,000 |
| B | nearest, per-layer scale | 0 | No | 0 |  | 63.85 | 63.94 | 63.94 | 63.94 | 0 / 130,260,000 |
| C | activation-aware | 1024 | No | 0 |  | 96.40 | 96.31 | 96.31 | 96.31 | 0 / 130,260,000 |
| D | + channel scale | 1024 | No | 0 |  | 97.55 | 97.48 | 97.48 | 97.48 | 0 / 130,260,000 |
| E | layer reconstruction | 1024 | No | 0 |  | 98.72 | 98.75 | 98.75 | 98.75 | 0 / 130,260,000 |
| F | + activation calibration | 1024 | No | 0 |  | 98.79 | 98.69 | 98.69 | 98.69 | 0 / 130,260,000 |
| G | soft recon 100 steps, lr 1e-3 | 1024 | No | 100 | 98.70 | 98.72 | 98.75 | 98.75 | 98.75 | 0 / 130,260,000 |
| H | soft recon 300 steps, lr 1e-3 | 1024 | No | 300 | 98.66 | 98.72 | 98.75 | 98.75 | 98.75 | 0 / 130,260,000 |
| G2 | soft recon 100 steps, lr 5e-2 | 1024 | No | 100 | 98.75 | 98.77 | 98.80 | 98.80 | 98.80 | 0 / 130,260,000 |
| H2 | soft recon 300 steps, lr 5e-2 | 1024 | No | 300 | 98.47 | 98.74 | 98.83 | 98.83 | 98.83 | 0 / 130,260,000 |

FP32 with its input and activations on the 17 levels (weights untouched): 99.00%

## Layer reconstruction error (z-space nMSE, calibration images)

| | C1 | C3 | C5 | F6 | OUT |
|---|--:|--:|--:|--:|--:|
| B0 | 1.8667 | 1.0118 | 2.1063 | 1.0077 | 1.0000 |
| B | 0.1913 | 0.3306 | 0.5975 | 0.8035 | 0.7334 |
| C | 0.0605 | 0.1524 | 0.1754 | 0.2185 | 0.1431 |
| D | 0.0377 | 0.1121 | 0.1326 | 0.1806 | 0.1037 |
| E | 0.0205 | 0.0465 | 0.0375 | 0.0517 | 0.0193 |
| F | 0.0205 | 0.0475 | 0.0372 | 0.0501 | 0.0186 |
| G | 0.0205 | 0.0465 | 0.0375 | 0.0517 | 0.0193 |
| H | 0.0205 | 0.0465 | 0.0375 | 0.0517 | 0.0193 |
| G2 | 0.0208 | 0.0465 | 0.0374 | 0.0517 | 0.0194 |
| H2 | 0.0205 | 0.0453 | 0.0375 | 0.0512 | 0.0174 |

## Progressive conversion, method C

| Converted layers | Accuracy | layer nMSE_z |
|---|--:|--:|
| none (FP32) | 99.13 (+0.00) |  |
| none, FP32 with 17-level activations | 99.00 (-0.13) |  |
| C1 | 96.87 (-2.26) | 0.0605 |
| C1+C3 | 95.87 (-3.26) | 0.1524 |
| C1+C3+C5 | 96.36 (-2.77) | 0.1754 |
| C1+C3+C5+F6 | 96.42 (-2.71) | 0.2185 |
| C1+C3+C5+F6+OUT | 96.31 (-2.82) | 0.1431 |

## Progressive conversion, method D

| Converted layers | Accuracy | layer nMSE_z |
|---|--:|--:|
| none (FP32) | 99.13 (+0.00) |  |
| none, FP32 with 17-level activations | 99.00 (-0.13) |  |
| C1 | 98.63 (-0.50) | 0.0377 |
| C1+C3 | 97.97 (-1.16) | 0.1121 |
| C1+C3+C5 | 97.41 (-1.72) | 0.1326 |
| C1+C3+C5+F6 | 97.49 (-1.64) | 0.1806 |
| C1+C3+C5+F6+OUT | 97.48 (-1.65) | 0.1037 |

## Progressive conversion, method E

| Converted layers | Accuracy | layer nMSE_z |
|---|--:|--:|
| none (FP32) | 99.13 (+0.00) |  |
| none, FP32 with 17-level activations | 99.00 (-0.13) |  |
| C1 | 98.86 (-0.27) | 0.0205 |
| C1+C3 | 98.83 (-0.30) | 0.0465 |
| C1+C3+C5 | 98.84 (-0.29) | 0.0375 |
| C1+C3+C5+F6 | 98.76 (-0.37) | 0.0517 |
| C1+C3+C5+F6+OUT | 98.75 (-0.38) | 0.0193 |

## Progressive conversion, method F

| Converted layers | Accuracy | layer nMSE_z |
|---|--:|--:|
| none (FP32) | 99.13 (+0.00) |  |
| none, FP32 with 17-level activations | 99.00 (-0.13) |  |
| C1 | 98.87 (-0.26) | 0.0205 |
| C1+C3 | 98.84 (-0.29) | 0.0475 |
| C1+C3+C5 | 98.75 (-0.38) | 0.0372 |
| C1+C3+C5+F6 | 98.70 (-0.43) | 0.0501 |
| C1+C3+C5+F6+OUT | 98.69 (-0.44) | 0.0186 |
