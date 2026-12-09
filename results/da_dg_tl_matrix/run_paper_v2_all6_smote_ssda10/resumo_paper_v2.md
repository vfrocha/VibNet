# Resumo — TabVibNet (`paper_v2_all6_smote`)

- **Diretório:** `/home/vfrocha/VibNet-1D/results/da_dg_tl_matrix/run_paper_v2_all6_smote_ssda10`
- **Seed / Rounds:** `seed=42`, `1 round`
- **Pool de Pré-Treino:** `All6_SMOTE` (6000 janelas, `141` features)
- **Conversão de Unidades Físicas:** `False` (nenhuma conversão `g -> m/s^2`)
- **Ordem no Sinal:** `(1) Detrend linear -> (2) RMS_ref do sinal detrended`
- **Ordem Tabular:** `(1) StandardScaler (fit apenas reais de treino) -> (2) SMOTE intra-dataset`

## Justificativa do `cap = 1.000`

cap = 1.000 janelas por base (total = 6.000 janelas no pool All6_SMOTE): balanceia contribuição uniforme (16,67%) entre as 6 fontes heterogêneas de 1,0 s no TabNetPretrainer sem dominância do IMS (3.972 janelas nativas -> subamostragem estratificada para 1.000) nem síntese excessiva via SMOTE nas fontes menores (ex.: MFPT = 78 -> oversampling moderado; Electric_Motor contém classe minoritária com 4 janelas permitindo SMOTE seguro k_neighbors=3).

## DG Zero-Shot (8 Classes)

| Alvo | Folds | Macro-F1 | Accuracy | Out-of-Target Rate |
|---|---:|---:|---:|---:|
| CWRU_12k | 4 | 0.0128 ± 0.0137 | 0.0141 ± 0.0189 | N/A |
| CWRU_48k | 3 | 0.0031 ± 0.0044 | 0.0017 ± 0.0024 | N/A |
| PU | 4 | 0.1117 ± 0.0482 | 0.1745 ± 0.0921 | N/A |

## DA SSDA 10/90 (5 Classes, Euclidiana Pura 16-d + PyTorch Full FT)

| Alvo | Folds | Macro-F1 (90% Teste) | Accuracy (90% Teste) | Pseudo-Label Acc | Pseudo-Label Macro-F1 |
|---|---:|---:|---:|---:|---:|
| CWRU_12k | 4 | 0.4916 ± 0.0331 | 0.4593 ± 0.0408 | 0.4203 ± 0.0419 | 0.4545 ± 0.0264 |
| CWRU_48k | 3 | 0.3155 ± 0.1383 | 0.3886 ± 0.1504 | 0.4199 ± 0.0688 | 0.3889 ± 0.0522 |
| PU | 4 | 0.6733 ± 0.1647 | 0.7281 ± 0.1181 | 0.7250 ± 0.0619 | 0.6808 ± 0.0423 |

## TL LOCO — TabNet Full Fine-Tuning vs Baselines VibData

| Alvo | TabNet Full FT | TabNet Scratch (VibData) | RandomForest (VibData) | SVM (VibData) | LightGBM (VibData) |
|---|---:|---:|---:|---:|---:|
| CWRU_12k | 0.8574 ± 0.0546 | 0.8312 ± 0.0503 | 0.9102 ± 0.0592 | 0.8989 ± 0.0599 | 0.9258 ± 0.0459 |
| CWRU_48k | 0.0853 ± 0.0472 | 0.1991 ± 0.0612 | 0.1365 ± 0.0690 | 0.0916 ± 0.0317 | 0.1523 ± 0.0806 |
| PU | 0.7935 ± 0.2676 | 0.8041 ± 0.2503 | 0.8578 ± 0.2254 | 0.8154 ± 0.2547 | 0.8719 ± 0.2091 |
| HUST_Gearbox | 0.7609 ± 0.1701 | 0.7520 ± 0.1606 | 0.7920 ± 0.1413 | 0.8083 ± 0.1833 | 0.7656 ± 0.1716 |
| UOEMD | 0.6732 ± 0.1105 | 0.6405 ± 0.1050 | 0.8664 ± 0.1389 | 0.7664 ± 0.1224 | 0.8491 ± 0.1680 |
