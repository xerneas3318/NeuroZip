# Where NeuroZip keeps the signal: space and time, per subject

10 subjects, low tier, seed 0. r = log(MSE NeuroZip / MSE fidelity); negative = NeuroZip keeps that part better than fidelity. pref = mean r in the region minus mean r elsewhere (negative = region favored). Space: 13 occipito-temporal channels vs 10,000 random 13-channel sets. Time: window vs all circular shifts. One-sided p. Reconstruction error only: no judge involved.

## single

| subject | space pref | space p | N170_true_148_200ms pref | p | hackathon_label_292_332ms pref | p |
|---|---|---|---|---|---|---|
| sub-01 | -0.0846 | 0.0238 | -0.0047 | 0.208 | +0.0052 | 0.752 |
| sub-02 | -0.0815 | 0.0007 | -0.0155 | 0.164 | -0.0022 | 0.320 |
| sub-03 | -0.0816 | 0.0079 | -0.0103 | 0.212 | -0.0139 | 0.148 |
| sub-04 | -0.1034 | 0.0002 | -0.0409 | 0.156 | -0.0288 | 0.300 |
| sub-05 | -0.0469 | 0.0046 | -0.0132 | 0.136 | -0.0068 | 0.324 |
| sub-06 | -0.0308 | 0.1346 | -0.0173 | 0.176 | -0.0107 | 0.316 |
| sub-07 | -0.0976 | 0.0008 | -0.0108 | 0.064 | -0.0003 | 0.448 |
| sub-08 | -0.0937 | 0.0229 | -0.0300 | 0.164 | -0.0082 | 0.360 |
| sub-09 | -0.0800 | 0.0040 | +0.0079 | 0.916 | +0.0097 | 1.000 |
| sub-10 | -0.0241 | 0.1789 | -0.0176 | 0.156 | -0.0081 | 0.244 |
| **favored in** | 10/10 | p<0.05 in 8 | 9/10 | p<0.05 in 0 | 8/10 | p<0.05 in 0 |

## avg80

| subject | space pref | space p | N170_true_148_200ms pref | p | hackathon_label_292_332ms pref | p |
|---|---|---|---|---|---|---|
| sub-01 | -0.2635 | 0.0039 | +0.0974 | 0.888 | -0.1057 | 0.132 |
| sub-02 | +0.0474 | 0.6534 | +0.0030 | 0.564 | -0.1138 | 0.240 |
| sub-03 | +0.3168 | 0.9830 | -0.1276 | 0.024 | +0.1240 | 0.988 |
| sub-04 | -0.2398 | 0.0372 | -0.0452 | 0.392 | -0.0834 | 0.260 |
| sub-05 | -0.2388 | 0.0425 | -0.0111 | 0.400 | +0.0772 | 0.824 |
| sub-06 | +0.0405 | 0.6163 | +0.2122 | 0.936 | -0.1130 | 0.304 |
| sub-07 | -0.0666 | 0.3302 | -0.1145 | 0.240 | -0.1732 | 0.068 |
| sub-08 | -0.0792 | 0.3109 | +0.1102 | 0.840 | +0.0150 | 0.568 |
| sub-09 | +0.0013 | 0.5127 | +0.1791 | 0.760 | +0.2697 | 0.948 |
| sub-10 | +0.0039 | 0.5121 | +0.0588 | 0.768 | -0.1398 | 0.080 |
| **favored in** | 5/10 | p<0.05 in 3 | 4/10 | p<0.05 in 1 | 6/10 | p<0.05 in 0 |
