# FP32 VGG16-BN -> hard CPC VGG16 (CIFAR-10 test, 10,000 images)

| Run | Calib. images | FP32 | FP32 act-q | hard | hard-q | exact | hard-q vs exact pred. mismatches |
|---|--:|--:|--:|--:|--:|--:|--:|
| D_aa_channel_scale | 4096 | 93.73 | 92.27 | 86.83 | 86.54 | 86.54 | 0 |
| E_layer_recon | 4096 | 93.73 | 92.27 | 91.10 | 91.35 | 91.35 | 0 |

## Progressive conversion, D_aa_channel_scale

| Converted | Accuracy | layer nMSE_z |
|---|--:|--:|
| none (FP32, black padding) | 93.73 |  |
| none, 17-level input and activations | 92.27 |  |
| conv0 | 79.58 | 0.1530 |
| conv0..conv1 | 87.60 | 0.2193 |
| conv0..conv2 | 87.49 | 0.1984 |
| conv0..conv3 | 86.31 | 0.1500 |
| conv0..conv4 | 87.67 | 0.1583 |
| conv0..conv5 | 85.17 | 0.1733 |
| conv0..conv6 | 83.02 | 0.1691 |
| conv0..conv7 | 85.19 | 0.2030 |
| conv0..conv8 | 86.01 | 0.2594 |
| conv0..conv9 | 86.02 | 0.2283 |
| conv0..conv10 | 86.50 | 0.2226 |
| conv0..conv11 | 86.60 | 0.1877 |
| conv0..conv12 | 86.56 | 0.1382 |
| conv0..fc1 | 86.44 | 0.1063 |
| conv0..fc2 | 86.50 | 0.0749 |
| conv0..OUT | 86.54 | 0.1295 |

## Progressive conversion, E_layer_recon

| Converted | Accuracy | layer nMSE_z |
|---|--:|--:|
| none (FP32, black padding) | 93.73 |  |
| none, 17-level input and activations | 92.27 |  |
| conv0 | 88.84 | 0.0609 |
| conv0..conv1 | 91.53 | 0.0867 |
| conv0..conv2 | 92.05 | 0.0765 |
| conv0..conv3 | 91.77 | 0.0640 |
| conv0..conv4 | 91.70 | 0.0673 |
| conv0..conv5 | 91.16 | 0.0733 |
| conv0..conv6 | 90.65 | 0.0787 |
| conv0..conv7 | 91.51 | 0.0924 |
| conv0..conv8 | 91.47 | 0.0902 |
| conv0..conv9 | 91.38 | 0.0705 |
| conv0..conv10 | 91.52 | 0.0501 |
| conv0..conv11 | 91.46 | 0.0343 |
| conv0..conv12 | 91.40 | 0.0207 |
| conv0..fc1 | 91.34 | 0.0115 |
| conv0..fc2 | 91.33 | 0.0078 |
| conv0..OUT | 91.35 | 0.0136 |
