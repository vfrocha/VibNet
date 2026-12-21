# Análise Estatística Não-Paramétrica Pareada (`macro_f1`, alpha=0.05)

## 1. Testes Omnibus de Friedman e Distância Crítica de Nemenyi

| Escopo | Família | N blocos | k modelos | chi2 | p-valor | CD Nemenyi | Top Ranks |
|---|---|---:|---:|---:|---:|---:|---|
| PER_DATASET::CWRU_12k | All_Available_Models | 12 | 48 | 524.673 | 6.346e-82 | 22.7098 | multiscale_resnet1d__contrastive_1d__tl_ft=2.04, multiscale_resnet1d__multihead_sup__tl_ft=4.04, resnet18_1d__multihead_sup__tl_ft=4.42, multiscale_resnet1d__mae_1d__tl_ft=5.83, resnet18_1d__contrastive_1d__tl_ft=5.92 |
| PER_DATASET::CWRU_48k | All_Available_Models | 9 | 48 | 154.992 | 1.859e-13 | 26.2230 | multiscale_resnet1d__contrastive_1d__ssda=9.67, resnet18_1d__contrastive_1d__ssda=11.89, cnn1d_bigru__contrastive_1d__ssda=12.44, resnet18_1d__mae_1d__ssda=12.44, wdcnn_resnet1d__mae_1d__tl_lp=12.67 |
| PER_DATASET::HUST_Gearbox | All_Available_Models | 18 | 24 | 166.663 | 9.125e-24 | 8.5731 | cnn1d_bigru__mae_1d__tl_ft=6.94, wdcnn_resnet1d__multihead_sup__tl_ft=7.33, wdcnn_resnet1d__mae_1d__tl_ft=8.03, resnet18_1d__multihead_sup__tl_ft=8.17, multiscale_resnet1d__multihead_sup__tl_ft=8.53 |
| PER_DATASET::PU | All_Available_Models | 12 | 48 | 477.870 | 1.139e-72 | 22.7098 | resnet18_1d__contrastive_1d__tl_ft=4.46, multiscale_resnet1d__multihead_sup__tl_ft=5.04, wdcnn_resnet1d__contrastive_1d__tl_ft=5.29, multiscale_resnet1d__mae_1d__tl_ft=6.62, resnet18_1d__multihead_sup__tl_ft=6.75 |
| PER_DATASET::UOEMD | All_Available_Models | 48 | 24 | 939.778 | 8.317e-184 | 5.2499 | multiscale_resnet1d__multihead_sup__tl_ft=4.20, resnet18_1d__multihead_sup__tl_ft=4.23, multiscale_resnet1d__mae_1d__tl_ft=4.57, resnet18_1d__mae_1d__tl_ft=4.94, multiscale_resnet1d__contrastive_1d__tl_ft=5.22 |
| GLOBAL_ALL5_TARGETS | All_Available_Models | 99 | 24 | 1233.351 | 2.563e-246 | 3.6556 | resnet18_1d__multihead_sup__tl_ft=5.89, multiscale_resnet1d__contrastive_1d__tl_ft=6.37, multiscale_resnet1d__multihead_sup__tl_ft=6.38, resnet18_1d__contrastive_1d__tl_ft=6.39, multiscale_resnet1d__mae_1d__tl_ft=6.75 |
| GLOBAL_BEARING3_WITH_DG | All_Available_Models | 33 | 48 | 833.214 | 2.034e-144 | 13.6945 | resnet18_1d__contrastive_1d__tl_ft=8.53, multiscale_resnet1d__contrastive_1d__tl_ft=9.73, resnet18_1d__multihead_sup__tl_ft=10.12, cnn1d_bigru__contrastive_1d__tl_ft=11.88, multiscale_resnet1d__mae_1d__tl_ft=12.65 |
| GLOBAL_ALL5_CANONICAL_FOLDS_DEDUP | All_Available_Models | 33 | 24 | 440.898 | 6.463e-79 | 6.3316 | resnet18_1d__multihead_sup__tl_ft=5.17, multiscale_resnet1d__multihead_sup__tl_ft=6.08, multiscale_resnet1d__contrastive_1d__tl_ft=6.11, resnet18_1d__contrastive_1d__tl_ft=6.35, multiscale_resnet1d__mae_1d__tl_ft=6.42 |

## 2. Comparações Globais Pareadas (Wilcoxon + Holm-Bonferroni)

_Sem comparações globais disponíveis._
