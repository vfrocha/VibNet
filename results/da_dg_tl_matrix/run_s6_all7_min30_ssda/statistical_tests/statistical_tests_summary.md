# Análise Estatística Não-Paramétrica Pareada (`macro_f1`, alpha=0.05)

## 1. Testes Omnibus de Friedman e Distância Crítica de Nemenyi

| Escopo | Família | N blocos | k modelos | chi2 | p-valor | CD Nemenyi | Top Ranks |
|---|---|---:|---:|---:|---:|---:|---|
| PER_DATASET::CWRU_12k | All_Available_Models | 32 | 20 | 566.723 | 5.237e-108 | 5.2413 | RandomForest_TL_LOCO=1.91, SVM_TL_LOCO=2.16, TabNet_TL_FineTuning=2.97, TabNet_TL_Scratch=3.88, LightGBM_TL_LOCO=4.53 |
| PER_DATASET::CWRU_12k | TL_LOCO_Models | 32 | 6 | 100.857 | 3.486e-20 | 1.3328 | RandomForest_TL_LOCO=1.91, SVM_TL_LOCO=2.16, TabNet_TL_FineTuning=2.97, TabNet_TL_Scratch=3.88, LightGBM_TL_LOCO=4.19, TabNet_TL_LinearProbing=5.91 |
| PER_DATASET::CWRU_12k | SSDA_10pct_Models | 32 | 9 | 134.608 | 3.131e-25 | 2.1236 | SVM_SSDA_10pctOnly=1.66, RF_SSDA_10pctOnly=2.62, LightGBM_SSDA_10pctOnly=3.97, TabNet_SSDA_10pctOnly_Scratch=3.97, RF_SSDA_Centroid100=6.22, TabNet_SSDA_Centroid100_Scratch=6.25, LightGBM_SSDA_Centroid100=6.53, SVM_SSDA_Centroid100=6.72, TabNet_SSDA_Prototype_FT=7.06 |
| PER_DATASET::CWRU_12k | DG_full141_Models | 32 | 5 | 110.775 | 4.974e-23 | 1.0782 | SVM_DG_SourceOnly=1.44, TabNet_DG_Scratch_SourceOnly=1.72, TabNet_DG=3.09, RandomForest_DG_SourceOnly=3.75, LightGBM_DG_SourceOnly=5.00 |
| PER_DATASET::CWRU_48k | All_Available_Models | 30 | 20 | 224.118 | 5.141e-37 | 5.4132 | TabNet_SSDA_10pctOnly_Scratch=3.57, TabNet_SSDA_Prototype_FT=6.73, TabNet_TL_LinearProbing=7.60, TabNet_SSDA_Centroid100_Scratch=8.03, LightGBM_SSDA_10pctOnly=8.55 |
| PER_DATASET::CWRU_48k | TL_LOCO_Models | 30 | 6 | 24.770 | 0.0001543 | 1.3765 | TabNet_TL_LinearProbing=2.60, LightGBM_TL_LOCO=2.88, TabNet_TL_FineTuning=3.20, TabNet_TL_Scratch=3.55, RandomForest_TL_LOCO=4.27, SVM_TL_LOCO=4.50 |
| PER_DATASET::CWRU_48k | SSDA_10pct_Models | 30 | 9 | 40.419 | 2.676e-06 | 2.1933 | TabNet_SSDA_10pctOnly_Scratch=2.53, TabNet_SSDA_Prototype_FT=4.20, TabNet_SSDA_Centroid100_Scratch=4.75, LightGBM_SSDA_10pctOnly=5.10, LightGBM_SSDA_Centroid100=5.20, RF_SSDA_Centroid100=5.30, SVM_SSDA_10pctOnly=5.53, RF_SSDA_10pctOnly=6.10, SVM_SSDA_Centroid100=6.28 |
| PER_DATASET::CWRU_48k | DG_full141_Models | 30 | 5 | 66.101 | 1.508e-13 | 1.1136 | SVM_DG_SourceOnly=1.60, TabNet_DG_Scratch_SourceOnly=2.50, TabNet_DG=2.73, RandomForest_DG_SourceOnly=3.85, LightGBM_DG_SourceOnly=4.32 |
| PER_DATASET::HUST_Gearbox | All_Available_Models | 30 | 15 | 97.736 | 1.286e-14 | 3.9159 | TabNet_TL_FineTuning=4.68, SVM_TL_LOCO=4.83, TabNet_TL_LinearProbing=5.68, TabNet_TL_Scratch=6.17, LightGBM_TL_LOCO=6.43 |
| PER_DATASET::HUST_Gearbox | TL_LOCO_Models | 30 | 6 | 13.667 | 0.01787 | 1.3765 | TabNet_TL_FineTuning=2.82, SVM_TL_LOCO=2.92, TabNet_TL_LinearProbing=3.38, TabNet_TL_Scratch=3.75, LightGBM_TL_LOCO=3.93, RandomForest_TL_LOCO=4.20 |
| PER_DATASET::HUST_Gearbox | SSDA_10pct_Models | 30 | 9 | 25.219 | 0.001427 | 2.1933 | TabNet_SSDA_Prototype_FT=3.73, TabNet_SSDA_Centroid100_Scratch=4.13, LightGBM_SSDA_Centroid100=4.55, SVM_SSDA_Centroid100=4.67, RF_SSDA_Centroid100=4.68, LightGBM_SSDA_10pctOnly=5.15, RF_SSDA_10pctOnly=5.75, SVM_SSDA_10pctOnly=5.93, TabNet_SSDA_10pctOnly_Scratch=6.40 |
| PER_DATASET::PU | All_Available_Models | 32 | 20 | 456.108 | 8.718e-85 | 5.2413 | LightGBM_SSDA_10pctOnly=4.34, LightGBM_TL_LOCO=5.22, RandomForest_TL_LOCO=5.25, SVM_TL_LOCO=5.50, RF_SSDA_10pctOnly=5.72 |
| PER_DATASET::PU | TL_LOCO_Models | 32 | 6 | 8.554 | 0.1283 | 1.3328 | RandomForest_TL_LOCO=3.00, LightGBM_TL_LOCO=3.12, SVM_TL_LOCO=3.41, TabNet_TL_FineTuning=3.53, TabNet_TL_Scratch=3.75, TabNet_TL_LinearProbing=4.19 |
| PER_DATASET::PU | SSDA_10pct_Models | 32 | 9 | 151.925 | 7.777e-29 | 2.1236 | LightGBM_SSDA_10pctOnly=2.00, RF_SSDA_10pctOnly=2.75, SVM_SSDA_10pctOnly=3.38, TabNet_SSDA_10pctOnly_Scratch=3.81, RF_SSDA_Centroid100=5.25, LightGBM_SSDA_Centroid100=6.25, TabNet_SSDA_Centroid100_Scratch=6.41, SVM_SSDA_Centroid100=7.03, TabNet_SSDA_Prototype_FT=8.12 |
| PER_DATASET::PU | DG_full141_Models | 32 | 5 | 34.710 | 5.327e-07 | 1.0782 | TabNet_DG=1.75, TabNet_DG_Scratch_SourceOnly=2.64, RandomForest_DG_SourceOnly=3.22, LightGBM_DG_SourceOnly=3.67, SVM_DG_SourceOnly=3.72 |
| PER_DATASET::UOEMD | All_Available_Models | 32 | 15 | 324.069 | 1.112e-60 | 3.7915 | RandomForest_TL_LOCO=1.78, LightGBM_TL_LOCO=1.84, SVM_TL_LOCO=2.94, TabNet_TL_FineTuning=4.69, TabNet_TL_Scratch=4.81 |
| PER_DATASET::UOEMD | TL_LOCO_Models | 32 | 6 | 118.855 | 5.485e-24 | 1.3328 | RandomForest_TL_LOCO=1.78, LightGBM_TL_LOCO=1.84, SVM_TL_LOCO=2.94, TabNet_TL_Scratch=4.25, TabNet_TL_FineTuning=4.28, TabNet_TL_LinearProbing=5.91 |
| PER_DATASET::UOEMD | SSDA_10pct_Models | 32 | 9 | 69.073 | 7.513e-12 | 2.1236 | RF_SSDA_10pctOnly=3.05, SVM_SSDA_10pctOnly=3.48, LightGBM_SSDA_10pctOnly=4.00, LightGBM_SSDA_Centroid100=4.47, SVM_SSDA_Centroid100=5.03, TabNet_SSDA_Centroid100_Scratch=5.20, RF_SSDA_Centroid100=5.80, TabNet_SSDA_10pctOnly_Scratch=6.72, TabNet_SSDA_Prototype_FT=7.25 |
| GLOBAL_ALL5_TARGETS | All_Available_Models | 156 | 15 | 500.354 | 7.802e-98 | 1.7172 | LightGBM_TL_LOCO=5.17, SVM_TL_LOCO=5.19, RandomForest_TL_LOCO=5.26, TabNet_TL_FineTuning=5.31, TabNet_TL_Scratch=6.06 |
| GLOBAL_ALL5_TARGETS | TL_LOCO_Models | 156 | 6 | 65.367 | 9.403e-13 | 0.6037 | RandomForest_TL_LOCO=3.00, SVM_TL_LOCO=3.17, LightGBM_TL_LOCO=3.19, TabNet_TL_FineTuning=3.37, TabNet_TL_Scratch=3.84, TabNet_TL_LinearProbing=4.43 |
| GLOBAL_ALL5_TARGETS | SSDA_10pct_Models | 156 | 9 | 122.618 | 9.544e-23 | 0.9618 | SVM_SSDA_10pctOnly=3.95, RF_SSDA_10pctOnly=4.01, LightGBM_SSDA_10pctOnly=4.02, TabNet_SSDA_10pctOnly_Scratch=4.69, TabNet_SSDA_Centroid100_Scratch=5.37, LightGBM_SSDA_Centroid100=5.41, RF_SSDA_Centroid100=5.46, SVM_SSDA_Centroid100=5.96, TabNet_SSDA_Prototype_FT=6.13 |
| GLOBAL_BEARING3_WITH_DG | All_Available_Models | 94 | 20 | 965.997 | 9.574e-193 | 3.0581 | TabNet_TL_FineTuning=6.05, LightGBM_TL_LOCO=6.21, RandomForest_TL_LOCO=6.21, SVM_TL_LOCO=6.54, TabNet_TL_Scratch=6.80 |
| GLOBAL_BEARING3_WITH_DG | TL_LOCO_Models | 94 | 6 | 25.999 | 8.927e-05 | 0.7777 | RandomForest_TL_LOCO=3.03, TabNet_TL_FineTuning=3.23, SVM_TL_LOCO=3.33, LightGBM_TL_LOCO=3.41, TabNet_TL_Scratch=3.73, TabNet_TL_LinearProbing=4.27 |
| GLOBAL_BEARING3_WITH_DG | SSDA_10pct_Models | 94 | 9 | 190.331 | 6.938e-37 | 1.2390 | TabNet_SSDA_10pctOnly_Scratch=3.46, SVM_SSDA_10pctOnly=3.48, LightGBM_SSDA_10pctOnly=3.66, RF_SSDA_10pctOnly=3.78, RF_SSDA_Centroid100=5.60, TabNet_SSDA_Centroid100_Scratch=5.82, LightGBM_SSDA_Centroid100=6.01, TabNet_SSDA_Prototype_FT=6.51, SVM_SSDA_Centroid100=6.69 |
| GLOBAL_BEARING3_WITH_DG | DG_full141_Models | 94 | 5 | 134.416 | 4.424e-28 | 0.6291 | SVM_DG_SourceOnly=2.27, TabNet_DG_Scratch_SourceOnly=2.28, TabNet_DG=2.52, RandomForest_DG_SourceOnly=3.60, LightGBM_DG_SourceOnly=4.33 |

## 2. Comparações Globais Pareadas (Wilcoxon + Holm-Bonferroni)

| Escopo | Família | Modelo A | Modelo B | N | Delta Médio (p.p.) | r Rank-Bisserial | W/T/L | p_raw | p_holm | Sig |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| GLOBAL_ALL5_TARGETS | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | LightGBM_SSDA_10pctOnly | 156 | -8.89 | -0.443 | 44/0/112 | 1.627e-06 | 1.301e-05 | SIM |
| GLOBAL_ALL5_TARGETS | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | LightGBM_SSDA_Centroid100 | 156 | -3.59 | -0.267 | 62/1/93 | 0.003957 | 0.01071 | SIM |
| GLOBAL_ALL5_TARGETS | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | LightGBM_TL_LOCO | 156 | -23.92 | -0.754 | 34/1/121 | 3.751e-16 | 4.502e-15 | SIM |
| GLOBAL_ALL5_TARGETS | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | RF_SSDA_10pctOnly | 156 | -8.64 | -0.410 | 48/0/108 | 8.948e-06 | 5.369e-05 | SIM |
| GLOBAL_ALL5_TARGETS | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | RF_SSDA_Centroid100 | 156 | -3.47 | -0.270 | 61/1/94 | 0.003571 | 0.01071 | SIM |
| GLOBAL_ALL5_TARGETS | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | RandomForest_TL_LOCO | 156 | -24.69 | -0.731 | 41/1/114 | 2.958e-15 | 3.254e-14 | SIM |
| GLOBAL_ALL5_TARGETS | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | SVM_SSDA_10pctOnly | 156 | -8.33 | -0.439 | 51/0/105 | 2.009e-06 | 1.406e-05 | SIM |
| GLOBAL_ALL5_TARGETS | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | SVM_SSDA_Centroid100 | 156 | -1.96 | -0.170 | 65/1/90 | 0.06655 | 0.06655 | não |
| GLOBAL_ALL5_TARGETS | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | SVM_TL_LOCO | 156 | -23.60 | -0.759 | 39/0/117 | 1.967e-16 | 2.557e-15 | SIM |
| GLOBAL_ALL5_TARGETS | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | TabNet_SSDA_10pctOnly_Scratch | 156 | -5.77 | -0.340 | 56/0/100 | 0.0002297 | 0.001149 | SIM |
| GLOBAL_ALL5_TARGETS | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | TabNet_SSDA_Centroid100_Scratch | 156 | -3.75 | -0.293 | 59/1/96 | 0.001567 | 0.006266 | SIM |
| GLOBAL_ALL5_TARGETS | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | TabNet_TL_FineTuning | 156 | -21.41 | -0.768 | 33/0/123 | 8.437e-17 | 1.181e-15 | SIM |
| GLOBAL_ALL5_TARGETS | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | TabNet_TL_LinearProbing | 156 | -10.66 | -0.642 | 37/0/119 | 3.65e-12 | 3.285e-11 | SIM |
| GLOBAL_ALL5_TARGETS | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | TabNet_TL_Scratch | 156 | -19.31 | -0.719 | 34/0/122 | 6.859e-15 | 6.859e-14 | SIM |
| GLOBAL_ALL5_TARGETS | TL_FineTuning_vs_TL_Models | TabNet_TL_FineTuning | LightGBM_TL_LOCO | 156 | -2.52 | -0.139 | 69/3/84 | 0.1369 | 0.1369 | não |
| GLOBAL_ALL5_TARGETS | TL_FineTuning_vs_TL_Models | TabNet_TL_FineTuning | RandomForest_TL_LOCO | 156 | -3.28 | -0.212 | 66/1/89 | 0.02211 | 0.04422 | SIM |
| GLOBAL_ALL5_TARGETS | TL_FineTuning_vs_TL_Models | TabNet_TL_FineTuning | SVM_TL_LOCO | 156 | -2.19 | -0.273 | 65/3/88 | 0.003411 | 0.01364 | SIM |
| GLOBAL_ALL5_TARGETS | TL_FineTuning_vs_TL_Models | TabNet_TL_FineTuning | TabNet_TL_LinearProbing | 156 | +10.75 | +0.612 | 110/0/46 | 3.36e-11 | 1.68e-10 | SIM |
| GLOBAL_ALL5_TARGETS | TL_FineTuning_vs_TL_Models | TabNet_TL_FineTuning | TabNet_TL_Scratch | 156 | +2.10 | +0.250 | 96/2/58 | 0.007136 | 0.02141 | SIM |
| GLOBAL_BEARING3_WITH_DG | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | LightGBM_DG_SourceOnly | 94 | +31.35 | +1.000 | 94/0/0 | 3.81e-17 | 7.238e-16 | SIM |
| GLOBAL_BEARING3_WITH_DG | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | LightGBM_SSDA_10pctOnly | 94 | -12.71 | -0.565 | 23/0/71 | 1.965e-06 | 9.823e-06 | SIM |
| GLOBAL_BEARING3_WITH_DG | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | LightGBM_SSDA_Centroid100 | 94 | -4.20 | -0.337 | 37/0/57 | 0.004545 | 0.01364 | SIM |
| GLOBAL_BEARING3_WITH_DG | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | LightGBM_TL_LOCO | 94 | -19.34 | -0.718 | 22/1/71 | 1.814e-09 | 2.176e-08 | SIM |
| GLOBAL_BEARING3_WITH_DG | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | RF_SSDA_10pctOnly | 94 | -13.10 | -0.604 | 23/0/71 | 3.748e-07 | 2.249e-06 | SIM |
| GLOBAL_BEARING3_WITH_DG | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | RF_SSDA_Centroid100 | 94 | -4.77 | -0.381 | 35/0/59 | 0.001358 | 0.005432 | SIM |
| GLOBAL_BEARING3_WITH_DG | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | RandomForest_DG_SourceOnly | 94 | +29.78 | +0.998 | 93/0/1 | 4.333e-17 | 7.799e-16 | SIM |
| GLOBAL_BEARING3_WITH_DG | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | RandomForest_TL_LOCO | 94 | -21.17 | -0.704 | 26/1/67 | 3.749e-09 | 4.124e-08 | SIM |
| GLOBAL_BEARING3_WITH_DG | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | SVM_DG_SourceOnly | 94 | +24.33 | +0.952 | 86/0/8 | 1.1e-15 | 1.65e-14 | SIM |
| GLOBAL_BEARING3_WITH_DG | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | SVM_SSDA_10pctOnly | 94 | -12.64 | -0.614 | 24/0/70 | 2.318e-07 | 1.623e-06 | SIM |
| GLOBAL_BEARING3_WITH_DG | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | SVM_SSDA_Centroid100 | 94 | -2.02 | -0.203 | 40/0/54 | 0.08724 | 0.08724 | não |
| GLOBAL_BEARING3_WITH_DG | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | SVM_TL_LOCO | 94 | -20.39 | -0.685 | 26/0/68 | 8.221e-09 | 7.861e-08 | SIM |
| GLOBAL_BEARING3_WITH_DG | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | TabNet_DG | 94 | +25.94 | +0.972 | 89/0/5 | 2.727e-16 | 4.493e-15 | SIM |
| GLOBAL_BEARING3_WITH_DG | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | TabNet_DG_Scratch_SourceOnly | 94 | +24.38 | +0.973 | 88/0/6 | 2.643e-16 | 4.493e-15 | SIM |
| GLOBAL_BEARING3_WITH_DG | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | TabNet_SSDA_10pctOnly_Scratch | 94 | -13.30 | -0.753 | 16/0/78 | 2.285e-10 | 3.2e-09 | SIM |
| GLOBAL_BEARING3_WITH_DG | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | TabNet_SSDA_Centroid100_Scratch | 94 | -4.32 | -0.333 | 36/0/58 | 0.005052 | 0.01364 | SIM |
| GLOBAL_BEARING3_WITH_DG | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | TabNet_TL_FineTuning | 94 | -21.09 | -0.732 | 22/0/72 | 7.111e-10 | 9.245e-09 | SIM |
| GLOBAL_BEARING3_WITH_DG | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | TabNet_TL_LinearProbing | 94 | -12.01 | -0.657 | 22/0/72 | 3.133e-08 | 2.506e-07 | SIM |
| GLOBAL_BEARING3_WITH_DG | SSDA_Prototype_FT_vs_All | TabNet_SSDA_Prototype_FT | TabNet_TL_Scratch | 94 | -19.55 | -0.686 | 23/0/71 | 7.861e-09 | 7.861e-08 | SIM |
| GLOBAL_BEARING3_WITH_DG | TL_FineTuning_vs_TL_Models | TabNet_TL_FineTuning | LightGBM_TL_LOCO | 94 | +1.75 | +0.105 | 46/0/48 | 0.3745 | 1 | não |
| GLOBAL_BEARING3_WITH_DG | TL_FineTuning_vs_TL_Models | TabNet_TL_FineTuning | RandomForest_TL_LOCO | 94 | -0.09 | -0.106 | 40/1/53 | 0.3751 | 1 | não |
| GLOBAL_BEARING3_WITH_DG | TL_FineTuning_vs_TL_Models | TabNet_TL_FineTuning | SVM_TL_LOCO | 94 | +0.70 | -0.037 | 49/0/45 | 0.7586 | 1 | não |
| GLOBAL_BEARING3_WITH_DG | TL_FineTuning_vs_TL_Models | TabNet_TL_FineTuning | TabNet_TL_LinearProbing | 94 | +9.07 | +0.562 | 63/0/31 | 2.197e-06 | 1.098e-05 | SIM |
| GLOBAL_BEARING3_WITH_DG | TL_FineTuning_vs_TL_Models | TabNet_TL_FineTuning | TabNet_TL_Scratch | 94 | +1.53 | +0.306 | 61/1/32 | 0.01042 | 0.0417 | SIM |
| GLOBAL_BEARING3_WITH_DG | DG_TabNet_vs_DG_Models | TabNet_DG | LightGBM_DG_SourceOnly | 94 | +5.42 | +0.879 | 78/11/5 | 3.509e-12 | 1.404e-11 | SIM |
| GLOBAL_BEARING3_WITH_DG | DG_TabNet_vs_DG_Models | TabNet_DG | RandomForest_DG_SourceOnly | 94 | +3.85 | +0.734 | 71/8/15 | 3.33e-09 | 9.991e-09 | SIM |
| GLOBAL_BEARING3_WITH_DG | DG_TabNet_vs_DG_Models | TabNet_DG | SVM_DG_SourceOnly | 94 | -1.61 | -0.217 | 34/0/60 | 0.06713 | 0.1343 | não |
| GLOBAL_BEARING3_WITH_DG | DG_TabNet_vs_DG_Models | TabNet_DG | TabNet_DG_Scratch_SourceOnly | 94 | -1.55 | -0.156 | 39/3/52 | 0.1956 | 0.1956 | não |
