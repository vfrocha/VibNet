# Resumo de Reunião — Matriz Experimental DA / DG / TL (VibNet-1D)

**Diretório de execução:** `/home/vfrocha/VibNet-1D/results/da_dg_tl_matrix/run_s5_all6_unified_loco`

## 1. Auditoria de Integridade

- **Jobs esperados:** `66` (`156` concluídos + `12` bloqueados esperados no `PU` sob `DG full_141`).
- **Jobs observados:** `66` (`66` concluídos + `0` bloqueados).
- **Jobs faltantes:** `0` | **Jobs extras:** `0` | **Divergências de status:** `0`.
- **NaNs inesperados (CSV / metrics.json):** `0` / `0`.
- **Paridade CSV vs JSON:** `OK` (`432` linhas).
- **Status geral de integridade:** **ÍNTEGRO (168/168)**.

## 2. Resumo Executivo por Protocolo e Alvo (Macro-F1, média ± std nas 3 seeds)

| Protocolo | Alvo | Melhor TabNet | TabNet Scratch | Transfer Gap (FT - Scratch) | Transfer Gap (Melhor TabNet - Scratch) | Melhor RF | Melhor SVM | Melhor Global |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `TL_LOCO` | `CWRU_12k` | 0.8615 ± 0.0139 (S6_All7 (FT)) | 0.8422 ± 0.0122 | +1.92 p.p. | +1.92 p.p. | 0.9082 ± 0.0017 (Independente de Fonte (TL_LOCO)) | 0.8951 ± 0.0000 (Independente de Fonte (TL_LOCO)) | **0.9235 ± 0.0018** (LightGBM_TL_LOCO (Independente de Fonte)) |
| `TL_LOCO` | `CWRU_48k` | 0.1601 ± 0.0761 (S6_All7 (LP)) | 0.1265 ± 0.0454 | +1.55 p.p. | +3.36 p.p. | 0.1282 ± 0.0183 (Independente de Fonte (TL_LOCO)) | 0.0749 ± 0.0000 (Independente de Fonte (TL_LOCO)) | **0.1792 ± 0.0059** (LightGBM_TL_LOCO (Independente de Fonte)) |
| `TL_LOCO` | `PU` | 0.8248 ± 0.0121 (S5_All6 (FT)) | 0.8408 ± 0.0178 | -1.60 p.p. | -1.60 p.p. | 0.8615 ± 0.0027 (Independente de Fonte (TL_LOCO)) | 0.8179 ± 0.0000 (Independente de Fonte (TL_LOCO)) | **0.8615 ± 0.0027** (RandomForest_TL_LOCO (Independente de Fonte)) |
| `TL_LOCO` | `HUST_Gearbox` | 0.8476 ± 0.0202 (S6_All7 (FT)) | 0.7661 ± 0.0313 | +8.15 p.p. | +8.15 p.p. | 0.8018 ± 0.0070 (Independente de Fonte (TL_LOCO)) | 0.8068 ± 0.0000 (Independente de Fonte (TL_LOCO)) | **0.8476 ± 0.0202** (TabNet_TL_FineTuning (S6_All7)) |
| `TL_LOCO` | `UOEMD` | 0.6799 ± 0.0055 (S5_All6 (FT)) | 0.6389 ± 0.0354 | +4.10 p.p. | +4.10 p.p. | 0.8636 ± 0.0066 (Independente de Fonte (TL_LOCO)) | 0.7607 ± 0.0000 (Independente de Fonte (TL_LOCO)) | **0.8636 ± 0.0066** (RandomForest_TL_LOCO (Independente de Fonte)) |
| `DA_20_80` | `CWRU_12k` | 0.4507 ± 0.0666 (S6_All7) | 0.6376 ± 0.0148 (Independente de Fonte (Target-Only 20%)) | — | — | 0.7039 ± 0.0158 (Independente de Fonte (Target-Only 20%)) | 0.7004 ± 0.0095 (Independente de Fonte (Target-Only 20%)) | **0.7039 ± 0.0158** (RandomForest_DA_TargetOnly20 (Independente de Fonte)) |
| `DA_20_80` | `CWRU_48k` | 0.2234 ± 0.0606 (S5_All6) | 0.2508 ± 0.0320 (S6_All7 (TabNet_DA_SourcePlusTarget20_Scratch)) | — | — | 0.1874 ± 0.0137 (Independente de Fonte (Target-Only 20%)) | 0.2061 ± 0.0313 (S5_All6 (DA_SourcePlusTarget20)) | **0.2555 ± 0.0825** (LightGBM_DA_TargetOnly20 (Independente de Fonte)) |
| `DA_20_80` | `PU` | 0.7073 ± 0.0586 (S6_All7) | 0.7894 ± 0.0034 (Independente de Fonte (Target-Only 20%)) | — | — | 0.8245 ± 0.0043 (Independente de Fonte (Target-Only 20%)) | 0.8065 ± 0.0090 (Independente de Fonte (Target-Only 20%)) | **0.8386 ± 0.0299** (LightGBM_DA_TargetOnly20 (Independente de Fonte)) |
| `DG_full_141` | `CWRU_12k` | 0.1767 ± 0.0882 (S6_All7) | 0.1590 ± 0.0673 (S5_All6 (TabNet_DG_Scratch_SourceOnly)) | — | — | 0.0695 ± 0.0093 (S5_All6 (DG_SourceOnly)) | 0.1376 ± 0.0030 (S5_All6 (DG_SourceOnly)) | **0.1767 ± 0.0882** (TabNet_DG (S6_All7)) |
| `DG_full_141` | `CWRU_48k` | 0.0884 ± 0.1115 (S6_All7) | 0.0389 ± 0.0343 (S5_All6 (TabNet_DG_Scratch_SourceOnly)) | — | — | 0.0220 ± 0.0147 (S5_All6 (DG_SourceOnly)) | 0.1511 ± 0.0051 (S5_All6 (DG_SourceOnly)) | **0.1511 ± 0.0051** (SVM_DG_SourceOnly (S5_All6)) |
| `DG_full_141` | `PU` | 0.2244 ± 0.0133 (S6_All7) | 0.1637 ± 0.0144 (S5_All6 (TabNet_DG_Scratch_SourceOnly)) | — | — | 0.1761 ± 0.0379 (S5_All6 (DG_SourceOnly)) | 0.1310 ± 0.0016 (S5_All6 (DG_SourceOnly)) | **0.2244 ± 0.0133** (TabNet_DG (S6_All7)) |

## 3. Destaques Rápidos por Protocolo

- **TL (LOCO):** Transfer Gap (`Fine-Tuning − Scratch`) positivo em **4/5** alvos (`CWRU_12k`: +1.92 p.p., `CWRU_48k`: +1.55 p.p., `HUST_Gearbox`: +8.15 p.p., `UOEMD`: +4.10 p.p.); negativo em **1/5** (`PU`: -1.60 p.p.). Considerando o melhor TabNet (`max(FT, LP) − Scratch`), o Transfer Gap é positivo em **4/5** alvos (`CWRU_12k`: +1.92 p.p. [S6_All7 (FT)], `CWRU_48k`: +3.36 p.p. [S6_All7 (LP)], `HUST_Gearbox`: +8.15 p.p. [S6_All7 (FT)], `UOEMD`: +4.10 p.p. [S5_All6 (FT)]).
- **DG (`full_141` com calibração saudável no `PU` e quebra por fold LOCO):** `CWRU_12k`: TabNet=0.1767 ± 0.0882 (S6_All7), Global=0.1767 ± 0.0882 (TabNet_DG (S6_All7)); `CWRU_48k`: TabNet=0.0884 ± 0.1115 (S6_All7), Global=0.1511 ± 0.0051 (SVM_DG_SourceOnly (S5_All6)); `PU`: TabNet=0.2244 ± 0.0133 (S6_All7), Global=0.2244 ± 0.0133 (TabNet_DG (S6_All7)).
- **DA (20% adaptação / 80% teste):** Resultados completos por fonte (`S1–S4`) e comparação TabNet (cabeça expandida) vs. RF/SVM (`Target-Only 20%` e `Source+Target 20%`) disponíveis na aba `DA_20_80` da planilha.
