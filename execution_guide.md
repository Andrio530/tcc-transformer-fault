# Guia de Execução — Correções + Avaliação de Horizontes

## O que foi implementado

| Arquivo | Mudança |
|---|---|
| [`trainer.py`](file:///c:/Users/andriogabriel.eppin/.gemini/antigravity-ide/scratch/tcc-transformer-fault/src/lstm/trainer.py) | Desnormaliza `y_test` e `y_pred` antes de calcular métricas → MAE/RMSE em ppm |
| [`run_lstm.py`](file:///c:/Users/andriogabriel.eppin/.gemini/antigravity-ide/scratch/tcc-transformer-fault/src/lstm/run_lstm.py) | `_renomear_saidas()` usa `move` em vez de `copy` (sem arquivo duplicado) |
| [`multi_horizon_eval.py`](file:///c:/Users/andriogabriel.eppin/.gemini/antigravity-ide/scratch/tcc-transformer-fault/src/lstm/multi_horizon_eval.py) | **NOVO** — avalia 11 horizontes (h=1 a h=98 ≈ 7 semanas), 5 seeds, R²≥0.80 |

---

## Passo 1 — Recuperar JSON sem normalização do Git (local, 2 min)

```bash
# No terminal local, dentro da raiz do projeto:
git show HEAD~1:reports/metrics/lstm_test_results.json > reports/metrics/lstm_test_results_sem_norm.json
```

> [!NOTE]
> Se o HEAD~1 não tiver o arquivo correto, use `git log --oneline` para identificar o commit anterior ao experimento com normalização e substitua `HEAD~1` pelo hash correspondente.

---

## Passo 2 — Commit e push das correções (local, 5 min)

```bash
git add src/lstm/trainer.py src/lstm/run_lstm.py src/lstm/multi_horizon_eval.py
git commit -m "fix: desnormalizar metricas + multi_horizon_eval (ate 7 semanas, 5 seeds)"
git push
```

---

## Passo 3 — No Colab: pull e reexecutar treinamento final (GPU, ~40 min)

No Colab, na célula de setup:

```python
# Atualiza o código local
!git pull

# Reexecuta o treinamento final com normalização
# (necessário para obter MAE/RMSE em escala ppm com as correções aplicadas)
!python -m src.lstm.run_lstm --train-final --normalizar
```

**O que isso gera:**
- `reports/metrics/lstm_test_results_norm.json` — métricas em ppm ✓
- `data/processed/lstm_best_model_norm.keras` — melhor modelo salvo ✓
- `reports/figures/lstm_predictions_sample_norm.png` — previsões de amostra ✓
- `reports/figures/lstm_error_distribution_norm.png` — distribuição de erros ✓

---

## Passo 4 — No Colab: executar avaliação de horizontes (GPU, ~30 min)

```python
!python -m src.lstm.multi_horizon_eval --normalizar
```

> [!IMPORTANT]
> Este comando treina o modelo **5 seeds × 11 horizontes = 55 execuções de treinamento**. É demorado (~30 min com GPU T4). Não interrompa no meio.

**O que isso gera (todos separados, sem sobrescrever nada):**

| Arquivo | Conteúdo |
|---|---|
| `reports/metrics/lstm_multi_horizon_results_norm.json` | Todas as métricas por horizonte e seed (normalizado + ppm) |
| `reports/figures/lstm_multi_horizon_r2_norm.png` | R² por gás e R² médio vs horizonte (com linha de corte em 0.80) |
| `reports/figures/lstm_multi_horizon_mae_pct_norm.png` | MAE% por gás vs horizonte (com linha de corte em 20%) |

**Log final esperado:**
```
=== RESULTADO FINAL ===
  Horizonte maximo aceitavel: h=XX passos
  Equivalente a: XXXh (X.X semanas)
  R2 medio no ponto de corte: 0.XXXX
  Criterio: R2 medio >= 0.80
```

---

## Passo 5 — Baixar resultados para análise local

No Colab:
```python
from google.colab import files

# Baixa os 3 arquivos principais
files.download('reports/metrics/lstm_test_results_norm.json')
files.download('reports/metrics/lstm_multi_horizon_results_norm.json')
files.download('reports/figures/lstm_multi_horizon_r2_norm.png')
files.download('reports/figures/lstm_multi_horizon_mae_pct_norm.png')
```

Ou, se usar Google Drive:
```python
# Copia para o Drive (recomendado para preservar tudo)
import shutil
shutil.copy('reports/metrics/lstm_multi_horizon_results_norm.json',
            '/content/drive/MyDrive/TCC/reports/metrics/')
shutil.copy('reports/figures/lstm_multi_horizon_r2_norm.png',
            '/content/drive/MyDrive/TCC/reports/figures/')
shutil.copy('reports/figures/lstm_multi_horizon_mae_pct_norm.png',
            '/content/drive/MyDrive/TCC/reports/figures/')
```

---

## O que analisar nos resultados

Ao abrir `lstm_multi_horizon_results_norm.json`, procure:

```json
"horizonte_max_aceitavel": {
    "h_passos": ...,       ← número de passos (×12h = horas)
    "h_horas":  ...,       ← horas totais
    "h_semanas": ...,      ← semanas (para comparar com o artigo)
    "r2_medio": ...,       ← R² no último horizonte aceitável
    "criterio": "R2 medio >= 0.8"
}
```

**Frase para o TCC:**
> *"O sistema LSTM manteve R² médio ≥ 0.80 até um horizonte de X horas (equivalente a Y semanas), comparável ao intervalo de [N] semanas reportado no artigo de referência [REF]."*

---

## Arquivos gerados — mapa completo

```
reports/
├── metrics/
│   ├── lstm_test_results_sem_norm.json      ← (Passo 1) resultado original sem norm
│   ├── lstm_test_results_norm.json          ← (Passo 3) métricas em ppm
│   └── lstm_multi_horizon_results_norm.json ← (Passo 4) horizontes completos
└── figures/
    ├── lstm_predictions_sample_norm.png     ← (Passo 3) previsões de amostra
    ├── lstm_error_distribution_norm.png     ← (Passo 3) distribuição de erros
    ├── lstm_multi_horizon_r2_norm.png       ← (Passo 4) degradação R²
    └── lstm_multi_horizon_mae_pct_norm.png  ← (Passo 4) degradação MAE%
```
