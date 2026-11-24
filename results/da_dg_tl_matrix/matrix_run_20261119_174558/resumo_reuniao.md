# Resumo de Reunião — Matriz Experimental DA / DG / TL (VibNet-1D)

**Diretório de execução:** `/home/vfrocha/VibNet-1D/results/da_dg_tl_matrix/matrix_run_20261119_174558`

## 1. Auditoria de Integridade

- **Jobs esperados:** `168` (`156` concluídos + `12` bloqueados esperados no `PU` sob `DG full_141`).
- **Jobs observados:** `168` (`156` concluídos + `12` bloqueados).
- **Jobs faltantes:** `0` | **Jobs extras:** `0` | **Divergências de status:** `0`.
- **NaNs inesperados (CSV / metrics.json):** `0` / `0`.
- **Paridade CSV vs JSON:** `OK` (`672` linhas).
- **Diretórios vazios residuais em `jobs/` (não pertencentes à matriz):** `DA__S1__HUST_Gearbox__seed42`.
- **Status geral de integridade:** **ÍNTEGRO (168/168)**.

## 2. Resumo Executivo por Protocolo e Alvo (Macro-F1, média ± std nas 3 seeds)

| Protocolo | Alvo | Melhor TabNet | TabNet Scratch | Transfer Gap (FT - Scratch) | Transfer Gap (Melhor TabNet - Scratch) | Melhor RF | Melhor SVM | Melhor Global |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `TL_LOCO` | `CWRU_12k` | 0.8593 ± 0.0091 (S3 (FT)) | 0.8422 ± 0.0122 | +1.71 p.p. | +1.71 p.p. | 0.9082 ± 0.0017 (Independente de Fonte (TL_LOCO)) | 0.8951 ± 0.0000 (Independente de Fonte (TL_LOCO)) | **0.9082 ± 0.0017** (RandomForest_TL_LOCO (Independente de Fonte)) |
| `TL_LOCO` | `CWRU_48k` | 0.2484 ± 0.0543 (S1 (LP)) | 0.1265 ± 0.0454 | +1.22 p.p. | +12.19 p.p. | 0.1282 ± 0.0183 (Independente de Fonte (TL_LOCO)) | 0.0749 ± 0.0000 (Independente de Fonte (TL_LOCO)) | **0.2484 ± 0.0543** (TabNet_TL_LinearProbing (S1)) |
| `TL_LOCO` | `PU` | 0.8343 ± 0.0487 (S3 (FT)) | 0.8408 ± 0.0178 | -0.65 p.p. | -0.65 p.p. | 0.8615 ± 0.0027 (Independente de Fonte (TL_LOCO)) | 0.8179 ± 0.0000 (Independente de Fonte (TL_LOCO)) | **0.8615 ± 0.0027** (RandomForest_TL_LOCO (Independente de Fonte)) |
| `TL_LOCO` | `HUST_Gearbox` | 0.8459 ± 0.0122 (S4 (FT)) | 0.7661 ± 0.0313 | +7.98 p.p. | +7.98 p.p. | 0.8018 ± 0.0070 (Independente de Fonte (TL_LOCO)) | 0.8068 ± 0.0000 (Independente de Fonte (TL_LOCO)) | **0.8459 ± 0.0122** (TabNet_TL_FineTuning (S4)) |
| `TL_LOCO` | `UOEMD` | 0.6783 ± 0.0081 (S2 (FT)) | 0.6389 ± 0.0354 | +3.94 p.p. | +3.94 p.p. | 0.8636 ± 0.0066 (Independente de Fonte (TL_LOCO)) | 0.7607 ± 0.0000 (Independente de Fonte (TL_LOCO)) | **0.8636 ± 0.0066** (RandomForest_TL_LOCO (Independente de Fonte)) |
| `DA_20_80` | `CWRU_12k` | 0.4770 ± 0.0586 (S2) | — | — | — | 0.6754 ± 0.0218 (Independente de Fonte (Target-Only 20%)) | 0.6718 ± 0.0646 (Independente de Fonte (Target-Only 20%)) | **0.6754 ± 0.0218** (RandomForest_DA_TargetOnly20 (Independente de Fonte)) |
| `DA_20_80` | `CWRU_48k` | 0.3495 ± 0.0248 (S3) | — | — | — | 0.5634 ± 0.0057 (S1 (DA_SourcePlusTarget20)) | 0.4980 ± 0.0145 (S3 (DA_SourcePlusTarget20)) | **0.5634 ± 0.0057** (RandomForest_DA_SourcePlusTarget20 (S1)) |
| `DA_20_80` | `PU` | 0.6455 ± 0.0642 (S2) | — | — | — | 0.9947 ± 0.0020 (Independente de Fonte (Target-Only 20%)) | 0.9864 ± 0.0056 (Independente de Fonte (Target-Only 20%)) | **0.9947 ± 0.0020** (RandomForest_DA_TargetOnly20 (Independente de Fonte)) |
| `DG_full_141` | `CWRU_12k` | 0.1822 ± 0.1022 (S4) | — | — | — | 0.3305 ± 0.0278 (S2 (DG_SourceOnly)) | 0.1376 ± 0.0030 (S4 (DG_SourceOnly)) | **0.3305 ± 0.0278** (RandomForest_DG_SourceOnly (S2)) |
| `DG_full_141` | `CWRU_48k` | 0.2802 ± 0.0692 (S3) | — | — | — | 0.1642 ± 0.0064 (S3 (DG_SourceOnly)) | 0.1625 ± 0.0000 (S2 (DG_SourceOnly)) | **0.2802 ± 0.0692** (TabNet_DG (S3)) |
| `DG_full_141` | `PU` | BLOCKED | — | — | — | BLOCKED | BLOCKED | BLOCKED |
| `DG_invariant_126` | `CWRU_12k` | 0.1773 ± 0.0848 (S2) | — | — | — | 0.3320 ± 0.0218 (S2 (DG_SourceOnly)) | 0.1372 ± 0.0074 (S4 (DG_SourceOnly)) | **0.3320 ± 0.0218** (RandomForest_DG_SourceOnly (S2)) |
| `DG_invariant_126` | `CWRU_48k` | 0.2189 ± 0.0167 (S3) | — | — | — | 0.1635 ± 0.0086 (S3 (DG_SourceOnly)) | 0.1673 ± 0.0052 (S2 (DG_SourceOnly)) | **0.2189 ± 0.0167** (TabNet_DG (S3)) |
| `DG_invariant_126` | `PU` | 0.2449 ± 0.0507 (S2) | — | — | — | 0.2447 ± 0.0020 (S3 (DG_SourceOnly)) | 0.2185 ± 0.0121 (S2 (DG_SourceOnly)) | **0.2449 ± 0.0507** (TabNet_DG (S2)) |

## 3. Destaques Rápidos por Protocolo

- **TL (LOCO):** Transfer Gap (`Fine-Tuning − Scratch`) positivo em **4/5** alvos (`CWRU_12k`: +1.71 p.p., `CWRU_48k`: +1.22 p.p., `HUST_Gearbox`: +7.98 p.p., `UOEMD`: +3.94 p.p.); negativo em **1/5** (`PU`: -0.65 p.p.). Considerando o melhor TabNet (`max(FT, LP) − Scratch`), o Transfer Gap é positivo em **4/5** alvos (`CWRU_12k`: +1.71 p.p. [S3 (FT)], `CWRU_48k`: +12.19 p.p. [S1 (LP)], `HUST_Gearbox`: +7.98 p.p. [S4 (FT)], `UOEMD`: +3.94 p.p. [S2 (FT)]).
- **DG (`141` vs `126` invariantes à escala):** Melhor TabNet em `CWRU_12k`: `141`=0.1822 vs `126`=0.1773 (-0.49 p.p.), `CWRU_48k`: `141`=0.2802 vs `126`=0.2189 (-6.13 p.p.). Em `PU` (bloqueado em `141` por Volts vs $\text{m/s}^2$), a ablação `DG_invariant_126` viabilizou a avaliação com melhor TabNet = `0.2449 ± 0.0507` (S2) e melhor global = `0.2449 ± 0.0507` (TabNet_DG (S2)).
- **DA (20% adaptação / 80% teste):** Resultados completos por fonte (`S1–S4`) e comparação TabNet (cabeça expandida) vs. RF/SVM (`Target-Only 20%` e `Source+Target 20%`) disponíveis na aba `DA_20_80` da planilha.
