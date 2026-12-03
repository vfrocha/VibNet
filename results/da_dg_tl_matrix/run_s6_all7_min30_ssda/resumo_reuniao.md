# Resumo de Reunião — Matriz Experimental DA / DG / TL (VibNet-1D)

**Diretório de execução:** `/home/vfrocha/VibNet-1D/results/da_dg_tl_matrix/run_s6_all7_min30_ssda`

## 1. Auditoria de Integridade

- **Jobs esperados:** `92` (`156` concluídos + `12` bloqueados esperados no `PU` sob `DG full_141`).
- **Jobs observados:** `92` (`92` concluídos + `0` bloqueados).
- **Jobs faltantes:** `0` | **Jobs extras:** `0` | **Divergências de status:** `0`.
- **NaNs inesperados (CSV / metrics.json):** `0` / `0`.
- **Paridade CSV vs JSON:** `OK` (`625` linhas).
- **Status geral de integridade:** **ÍNTEGRO (168/168)**.

## 2. Resumo Executivo por Protocolo e Alvo (Macro-F1, média ± std nas 3 seeds)

| Protocolo | Alvo | Melhor TabNet | TabNet Scratch | Transfer Gap (FT - Scratch) | Transfer Gap (Melhor TabNet - Scratch) | Melhor RF | Melhor SVM | Melhor Global |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `TL_LOCO` | `CWRU_12k` | 0.8500 ± 0.0152 (S6_All7 (FT)) | 0.8268 ± 0.0138 | +2.32 p.p. | +2.32 p.p. | 0.8745 ± 0.0170 (Independente de Fonte (TL_LOCO)) | 0.8742 ± 0.0100 (Independente de Fonte (TL_LOCO)) | **0.8745 ± 0.0170** (RandomForest_TL_LOCO (Independente de Fonte)) |
| `TL_LOCO` | `CWRU_48k` | 0.2039 ± 0.0895 (S6_All7 (LP)) | 0.1392 ± 0.0656 | +2.52 p.p. | +6.47 p.p. | 0.1268 ± 0.0533 (Independente de Fonte (TL_LOCO)) | 0.1007 ± 0.0507 (Independente de Fonte (TL_LOCO)) | **0.2039 ± 0.0895** (TabNet_TL_LinearProbing (S6_All7)) |
| `TL_LOCO` | `PU` | 0.7312 ± 0.0420 (S6_All7 (FT)) | 0.7331 ± 0.0573 | -0.18 p.p. | -0.18 p.p. | 0.7445 ± 0.0505 (Independente de Fonte (TL_LOCO)) | 0.7462 ± 0.0323 (Independente de Fonte (TL_LOCO)) | **0.7547 ± 0.0481** (LightGBM_TL_LOCO (Independente de Fonte)) |
| `TL_LOCO` | `HUST_Gearbox` | 0.7713 ± 0.0582 (S6_All7 (FT)) | 0.7219 ± 0.0476 | +4.94 p.p. | +4.94 p.p. | 0.6881 ± 0.0642 (Independente de Fonte (TL_LOCO)) | 0.7596 ± 0.0307 (Independente de Fonte (TL_LOCO)) | **0.7713 ± 0.0582** (TabNet_TL_FineTuning (S6_All7)) |
| `TL_LOCO` | `UOEMD` | 0.6111 ± 0.0100 (S6_All7 (FT)) | 0.6002 ± 0.0423 | +1.08 p.p. | +1.08 p.p. | 0.8464 ± 0.0199 (Independente de Fonte (TL_LOCO)) | 0.7494 ± 0.0160 (Independente de Fonte (TL_LOCO)) | **0.8464 ± 0.0199** (RandomForest_TL_LOCO (Independente de Fonte)) |
| `SSDA_Proto10` | `CWRU_12k` | 0.4690 ± 0.0199 (S6_All7) | 0.5433 ± 0.0252 (10%-Only) | -7.43 p.p. | -7.43 p.p. | 0.5898 ± 0.0389 (Independente de Fonte (SSDA 10%-Only)) | 0.6186 ± 0.0163 (Independente de Fonte (SSDA 10%-Only)) | **0.6186 ± 0.0163** (SVM_SSDA_10pctOnly (Independente de Fonte)) |
| `SSDA_Proto10` | `CWRU_48k` | 0.2221 ± 0.0652 (S6_All7) | 0.2714 ± 0.0414 (10%-Only) | -4.93 p.p. | -4.93 p.p. | 0.1694 ± 0.0638 (Independente de Fonte (SSDA Centroid-141 100%)) | 0.1530 ± 0.0354 (Independente de Fonte (SSDA 10%-Only)) | **0.2714 ± 0.0414** (TabNet_SSDA_10pctOnly_Scratch (Independente de Fonte)) |
| `SSDA_Proto10` | `PU` | 0.4387 ± 0.0391 (S6_All7) | 0.7088 ± 0.0409 (10%-Only) | -27.01 p.p. | -27.01 p.p. | 0.7604 ± 0.0281 (Independente de Fonte (SSDA 10%-Only)) | 0.7251 ± 0.0342 (Independente de Fonte (SSDA 10%-Only)) | **0.7778 ± 0.0529** (LightGBM_SSDA_10pctOnly (Independente de Fonte)) |
| `SSDA_Proto10` | `HUST_Gearbox` | 0.6707 ± 0.0444 (S6_All7) | 0.5425 ± 0.0628 (10%-Only) | +12.83 p.p. | +12.83 p.p. | 0.6443 ± 0.0420 (Independente de Fonte (SSDA Centroid-141 100%)) | 0.6350 ± 0.0268 (Independente de Fonte (SSDA Centroid-141 100%)) | **0.6707 ± 0.0444** (TabNet_SSDA_Prototype_FT (S6_All7)) |
| `SSDA_Proto10` | `UOEMD` | 0.2812 ± 0.0290 (S6_All7) | 0.2920 ± 0.0389 (10%-Only) | -1.08 p.p. | -1.08 p.p. | 0.4238 ± 0.0335 (Independente de Fonte (SSDA 10%-Only)) | 0.4080 ± 0.0099 (Independente de Fonte (SSDA 10%-Only)) | **0.4238 ± 0.0335** (RF_SSDA_10pctOnly (Independente de Fonte)) |
| `DG_full_141` | `CWRU_12k` | 0.0924 ± 0.0140 (S6_All7) | 0.1404 ± 0.0542 (S6_All7 (TabNet_DG_Scratch_SourceOnly)) | — | — | 0.0760 ± 0.0049 (S6_All7 (DG_SourceOnly)) | 0.1354 ± 0.0000 (S6_All7 (DG_SourceOnly)) | **0.1404 ± 0.0542** (TabNet_DG_Scratch_SourceOnly (S6_All7)) |
| `DG_full_141` | `CWRU_48k` | 0.0483 ± 0.0325 (S6_All7) | 0.0890 ± 0.0776 (S6_All7 (TabNet_DG_Scratch_SourceOnly)) | — | — | 0.0116 ± 0.0093 (S6_All7 (DG_SourceOnly)) | 0.1461 ± 0.0000 (S6_All7 (DG_SourceOnly)) | **0.1461 ± 0.0000** (SVM_DG_SourceOnly (S6_All7)) |
| `DG_full_141` | `PU` | 0.2300 ± 0.0111 (S6_All7) | 0.1826 ± 0.0635 (S6_All7 (TabNet_DG_Scratch_SourceOnly)) | — | — | 0.1547 ± 0.0260 (S6_All7 (DG_SourceOnly)) | 0.1326 ± 0.0011 (S6_All7 (DG_SourceOnly)) | **0.2300 ± 0.0111** (TabNet_DG (S6_All7)) |

## 3. Destaques Rápidos por Protocolo

- **TL (LOCO):** Transfer Gap (`Fine-Tuning − Scratch`) positivo em **4/5** alvos (`CWRU_12k`: +2.32 p.p., `CWRU_48k`: +2.52 p.p., `HUST_Gearbox`: +4.94 p.p., `UOEMD`: +1.08 p.p.); negativo em **1/5** (`PU`: -0.18 p.p.). Considerando o melhor TabNet (`max(FT, LP) − Scratch`), o Transfer Gap é positivo em **4/5** alvos (`CWRU_12k`: +2.32 p.p. [S6_All7 (FT)], `CWRU_48k`: +6.47 p.p. [S6_All7 (LP)], `HUST_Gearbox`: +4.94 p.p. [S6_All7 (FT)], `UOEMD`: +1.08 p.p. [S6_All7 (FT)]).
- **SSDA (`ssda_prototype_10pct` — 10% rotulados + 90% pseudo-rotulados sob LOCO):** `CWRU_12k`: `TabNet_SSDA_Prototype_FT`=0.4690 ± 0.0199 (S6_All7) vs `Scratch 10%`=0.5433 ± 0.0252 (10%-Only); `CWRU_48k`: `TabNet_SSDA_Prototype_FT`=0.2221 ± 0.0652 (S6_All7) vs `Scratch 10%`=0.2714 ± 0.0414 (10%-Only); `PU`: `TabNet_SSDA_Prototype_FT`=0.4387 ± 0.0391 (S6_All7) vs `Scratch 10%`=0.7088 ± 0.0409 (10%-Only); `HUST_Gearbox`: `TabNet_SSDA_Prototype_FT`=0.6707 ± 0.0444 (S6_All7) vs `Scratch 10%`=0.5425 ± 0.0628 (10%-Only); `UOEMD`: `TabNet_SSDA_Prototype_FT`=0.2812 ± 0.0290 (S6_All7) vs `Scratch 10%`=0.2920 ± 0.0389 (10%-Only).
- **DG (`full_141` com calibração saudável no `PU` e quebra por fold LOCO):** `CWRU_12k`: TabNet=0.0924 ± 0.0140 (S6_All7), Global=0.1404 ± 0.0542 (TabNet_DG_Scratch_SourceOnly (S6_All7)); `CWRU_48k`: TabNet=0.0483 ± 0.0325 (S6_All7), Global=0.1461 ± 0.0000 (SVM_DG_SourceOnly (S6_All7)); `PU`: TabNet=0.2300 ± 0.0111 (S6_All7), Global=0.2300 ± 0.0111 (TabNet_DG (S6_All7)).
