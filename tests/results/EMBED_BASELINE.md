# Embedding baseline and held-out tasks

10 subjects, seed 0. Target task = CLIP image retrieval through judge A (the judge NeuroZip trains against), 200-way, single trial. Held-out tasks, ground truth from the raw single trial: session = which of 4 recording sessions (chance 25%), decoder trained on raw train epochs (codecs) or on stored train embeddings (embeddings); alpha / theta / evoked = Pearson r with the raw value (codecs: formula on the reconstruction; embeddings: ridge trained on train embeddings).

| stored format | bits/sample | ratio vs fp16 | target top-5 % | session acc % (own-format decoder) | session acc % (raw-trained decoder) | alpha r | theta r | evoked r |
|---|---|---|---|---|---|---|---|---|
| Raw EEG (fp16) | 16.000 | 1× | 20.6 ± 5.0 | 97.9 ± 6.3 | – | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| Embedding, fp16 | 0.520 | 31× | 20.6 ± 5.0 | 33.5 ± 3.6 | – | 0.17 ± 0.06 | 0.07 ± 0.04 | 0.17 ± 0.07 |
| Embedding, int8 | 0.260 | 62× | 20.6 ± 5.0 | 33.2 ± 3.4 | – | 0.17 ± 0.06 | 0.07 ± 0.04 | 0.17 ± 0.07 |
| Embedding, binary | 0.032 | 492× | 17.8 ± 4.5 | 29.8 ± 1.8 | – | 0.12 ± 0.05 | 0.04 ± 0.02 | 0.10 ± 0.07 |
| Fidelity codec, low | 0.119 | 135× | 11.7 ± 4.1 | 55.4 ± 8.9 | 24.7 ± 2.7 | 0.60 ± 0.12 | 0.41 ± 0.16 | 0.85 ± 0.06 |
| NeuroZip, low | 0.139 | 115× | 18.6 ± 4.4 | 53.9 ± 9.9 | 25.3 ± 2.2 | 0.60 ± 0.11 | 0.34 ± 0.14 | 0.83 ± 0.07 |
| Fidelity codec, med | 0.204 | 78× | 11.5 ± 4.1 | 55.0 ± 10.2 | 24.8 ± 2.4 | 0.59 ± 0.12 | 0.39 ± 0.15 | 0.86 ± 0.04 |
| NeuroZip, med | 0.223 | 72× | 18.7 ± 4.3 | 54.2 ± 9.0 | 25.2 ± 1.7 | 0.59 ± 0.13 | 0.34 ± 0.13 | 0.84 ± 0.06 |
| Fidelity codec, high | 0.242 | 66× | 11.5 ± 3.5 | 55.3 ± 9.1 | 25.1 ± 2.5 | 0.59 ± 0.13 | 0.40 ± 0.15 | 0.85 ± 0.05 |
| NeuroZip, high | 0.251 | 64× | 18.5 ± 4.3 | 53.8 ± 10.0 | 25.7 ± 2.5 | 0.59 ± 0.13 | 0.34 ± 0.14 | 0.83 ± 0.09 |

## Paired comparisons (Δ = first − second, mean ± SD over subjects; wins; exact sign-flip p)

| comparison | metric | Δ | wins | p |
|---|---|---|---|---|
| NeuroZip low − Embedding binary | target_top5 | 0.80 ± 0.46 | 9/10 | 0.00391 |
| NeuroZip low − Embedding binary | session_acc | 24.03 ± 8.78 | 10/10 | 0.00195 |
| NeuroZip low − Embedding binary | alpha_r | 0.48 ± 0.15 | 10/10 | 0.00195 |
| NeuroZip low − Embedding binary | theta_r | 0.31 ± 0.14 | 10/10 | 0.00195 |
| NeuroZip low − Embedding binary | evoked_r | 0.73 ± 0.09 | 10/10 | 0.00195 |
| NeuroZip low − Embedding fp16 | target_top5 | -2.00 ± 0.78 | 0/10 | 0.00195 |
| NeuroZip low − Embedding fp16 | session_acc | 20.42 ± 7.68 | 10/10 | 0.00195 |
| NeuroZip low − Embedding fp16 | alpha_r | 0.44 ± 0.15 | 10/10 | 0.00195 |
| NeuroZip low − Embedding fp16 | theta_r | 0.27 ± 0.14 | 10/10 | 0.00195 |
| NeuroZip low − Embedding fp16 | evoked_r | 0.67 ± 0.08 | 10/10 | 0.00195 |
| NeuroZip low − Fidelity low | target_top5 | 6.97 ± 1.66 | 10/10 | 0.00195 |
| NeuroZip low − Fidelity low | session_acc | -1.49 ± 3.02 | 4/10 | 0.154 |
| NeuroZip low − Fidelity low | alpha_r | 0.00 ± 0.05 | 6/10 | 0.869 |
| NeuroZip low − Fidelity low | theta_r | -0.07 ± 0.03 | 0/10 | 0.00195 |
| NeuroZip low − Fidelity low | evoked_r | -0.01 ± 0.02 | 3/10 | 0.125 |
| NeuroZip high − Fidelity high | target_top5 | 7.00 ± 1.69 | 10/10 | 0.00195 |
| NeuroZip high − Fidelity high | session_acc | -1.47 ± 3.10 | 4/10 | 0.168 |
| NeuroZip high − Fidelity high | alpha_r | -0.00 ± 0.03 | 4/10 | 0.725 |
| NeuroZip high − Fidelity high | theta_r | -0.06 ± 0.04 | 1/10 | 0.00781 |
| NeuroZip high − Fidelity high | evoked_r | -0.02 ± 0.07 | 6/10 | 0.41 |
