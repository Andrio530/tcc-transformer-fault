# Plano: Correção de Métricas + Avaliação de Horizontes

## Contexto e Motivação

### A questão do horizonte — resposta direta

O h=1 (12h) **não é o horizonte final do projeto, é o horizonte de treinamento do modelo base**. Existe uma diferença fundamental entre os dois conceitos:

| Conceito | O que é | No seu projeto |
|---|---|---|
| **Horizonte de treinamento (h)** | Com quantos passos à frente o modelo foi treinado a prever | **h=1 (12h)** |
| **Horizonte de extrapolação** | Quantos passos à frente você consegue prever em sequência, usando as próprias previsões como entrada | **A ser medido** |

O que a LSTM aprendeu é: *"dados os últimos 50 timesteps (600h), qual será o próximo?"*. Para prever 2 passos à frente, você usa a previsão do passo 1 como parte da entrada do passo 2 — isso se chama **previsão recursiva** (ou iterada).

### Por que isso importa para o seu TCC

O pipeline completo é: `LSTM prediz gases → IGA-XGBoost classifica falha`. Portanto:

- **h=1 (12h)**: você detecta uma anomalia nas próximas 12h → ainda tem tempo de reação se o transformador opera 24/7
- **h=14 (168h = 1 semana)**: equivale à Semana 1 do artigo de referência → comparação direta
- **h=28 (336h = 2 semanas)**: equivale à Semana 2 do artigo → faixa onde o artigo mantém >90% de acurácia
- **h=70 (840h = 5 semanas)**: limite onde o artigo mantém acurácia aceitável (>85%)
- **h=98 (1.176h = 7 semanas)**: horizonte máximo do artigo de referência → acurácia cai para <72%

A pergunta *"até onde conseguimos prever com qualidade?"* é **diretamente relevante** para justificar o valor prático do sistema no TCC.

> [!IMPORTANT]
> Testar múltiplos horizontes de extrapolação é um experimento que **fortalece substancialmente a contribuição do TCC**, pois permite quantificar o "alcance preditivo" do sistema. É o que transforma o projeto de "modelo que funciona" para "sistema com utilidade prática mensurável".

### Referência: artigo base

O artigo de referência prevê um horizonte total de **7 semanas** à frente (dados de treino fev/2014 a jan/2015, projetando até início de março/2015). Resultados observados:

| Horizonte (semanas) | Acurácia classificação (DT/ANN) | Observação |
|---|---|---|
| 1–5 | >90% (exceção pontual: 78,6% na 3ª semana) | Faixa confiável |
| 6 | <85% | Início da degradação significativa |
| 7 | <72% | Limite prático |

**Métricas de regressão LSTM do artigo**: MAE <0,26; RMSE <0,34; MSE <0,12 (escala normalizada).

**Ressalva importante do artigo**: dados desbalanceados (242 normais vs 52 falhas) → acurácia global inflada pela classe majoritária. O KNN foi o mais estável (86,9% ± 8,3%). Os autores recomendam análise por matriz de confusão por classe.

> [!NOTE]
> Embora as bases de dados e intervalos de amostragem sejam diferentes (o artigo usa dados semanais, o seu usa dados a cada 12h), a **estrutura da degradação** (alta qualidade nos primeiros horizontes, queda gradual) deve seguir padrão similar. A comparação é válida em termos de tendência, não de valores absolutos.

---

## Escopo das Correções

### Correção 1 — Recuperar JSON original do Git (P0, 2 min)

Recuperar `lstm_test_results_sem_norm.json` do histórico Git para ter os dois resultados documentados.

### Correção 2 — Métricas em escala original (P1)

**O problema**: quando `normalizar=True`, `y_test` e `y_pred` estão em [0,1]. O `calcular_metricas()` opera nesse espaço, então MAE/RMSE reportados são em escala normalizada — não comparáveis com ppm nem com a literatura.

**A solução**: em `avaliar_com_multiplas_seeds()`, após obter `y_pred_test`, aplicar `scaler.inverse_transform()` em ambos antes de chamar `calcular_metricas()`. O R² continua calculado para verificação, mas agora os números absolutos (MAE/RMSE) estão em escala original.

**Arquivos a modificar:**
- [`trainer.py`](file:///c:/Users/andriogabriel.eppin/.gemini/antigravity-ide/scratch/tcc-transformer-fault/src/lstm/trainer.py): passar `scaler` para cálculo de métricas e desnormalizar antes de `calcular_metricas()`
- [`trainer.py`](file:///c:/Users/andriogabriel.eppin/.gemini/antigravity-ide/scratch/tcc-transformer-fault/src/lstm/trainer.py): corrigir `_renomear_saidas()` para não sobrescrever o JSON original (salvar diretamente com sufixo)

### Correção 3 — Avaliação de múltiplos horizontes (P2)

**O que é**: um novo script/função que pega o `lstm_best_model_norm.keras` já treinado e mede a degradação da qualidade de previsão conforme aumenta o horizonte de extrapolação recursiva.

**Como funciona a previsão recursiva**:
```
Input:   [t-49, t-48, ..., t-1, t₀] → prevê t₁
Input:   [t-48, t-47, ..., t₀, t̂₁] → prevê t₂  (usa previsão anterior)
Input:   [t-47, t-46, ..., t̂₁, t̂₂] → prevê t₃
...até h passos à frente
```

**Horizontes a testar** (alinhados com o artigo de referência):

| h (passos) | Horas | Equivalente | Justificativa |
|---|---|---|---|
| 1 | 12h | Baseline | Horizonte de treinamento original |
| 2 | 24h | 1 dia | Curtíssimo prazo |
| 4 | 48h | 2 dias | Curto prazo |
| 7 | 84h | ~3,5 dias | Meia semana |
| 14 | 168h | **1 semana** | = Semana 1 do artigo |
| 28 | 336h | **2 semanas** | = Semana 2 do artigo |
| 42 | 504h | **3 semanas** | = Semana 3 do artigo |
| 56 | 672h | **4 semanas** | = Semana 4 do artigo |
| 70 | 840h | **5 semanas** | = Semana 5 do artigo (limite >85%) |
| 84 | 1.008h | **6 semanas** | = Semana 6 do artigo (início queda) |
| 98 | 1.176h | **7 semanas** | = Semana 7 do artigo (horizonte máximo) |

**Métricas a reportar por horizonte**:
- MAE (escala original, ppm) por gás
- MAE% (MAE / média do gás × 100) por gás — para comparação relativa
- R² por gás
- R² médio entre gases — métrica resumo principal

**Critérios de corte para determinar horizonte máximo aceitável**:

| Critério | Threshold | Interpretação |
|---|---|---|
| **R² médio** | ≥ 0.80 | Previsão confiável para uso prático |
| **MAE%** | < 20% | Erro relativo aceitável por gás |
| **Joelho da curva** | Ponto de inflexão no gráfico R² vs h | Horizonte natural de degradação |

> [!TIP]
> O horizonte máximo aceitável será declarado como: *"O sistema mantém R² médio ≥ 0.80 até h=X (equivalente a Y horas / Z semanas de antecipação)"*. Isso permite comparação direta com o artigo de referência.

**Novo arquivo a criar:**
- [`src/lstm/multi_horizon_eval.py`](file:///c:/Users/andriogabriel.eppin/.gemini/antigravity-ide/scratch/tcc-transformer-fault/src/lstm/multi_horizon_eval.py): função de previsão recursiva + script de avaliação
- Gráfico 1: `reports/figures/lstm_multi_horizon_r2_degradation.png` — R² por gás e R² médio vs horizonte
- Gráfico 2: `reports/figures/lstm_multi_horizon_mae_pct.png` — MAE% por gás vs horizonte
- JSON: `reports/metrics/lstm_multi_horizon_results_norm.json` — todos os resultados numéricos

**Integração futura (fora deste escopo)**:

> [!NOTE]
> Após validar os horizontes na regressão (LSTM), uma etapa futura passará as previsões de concentração de gás para o IGA-XGBoost para medir a acurácia de classificação de falha por horizonte — equivalente à Tabela IX do artigo de referência. Isso será um plano separado e **não será implementado nesta etapa**.

---

## Proposed Changes

### Correção 1 — Git recovery (não requer modificação de código)

```bash
git show HEAD~1:reports/metrics/lstm_test_results.json > reports/metrics/lstm_test_results_sem_norm.json
```

---

### Correção 2 — trainer.py

#### [MODIFY] [trainer.py](file:///c:/Users/andriogabriel.eppin/.gemini/antigravity-ide/scratch/tcc-transformer-fault/src/lstm/trainer.py)

**Bloco de avaliação em `avaliar_com_multiplas_seeds()`** (linhas 247–255):
```diff
-        _, _, _, _, X_test, y_test, _ = preparar_datasets(
+        _, _, _, _, X_test, y_test, _ = preparar_datasets(
             w=w, h=LSTM_HORIZONTE, normalizar=normalizar
         )
         y_pred_test = model.predict(X_test, verbose=0)
 
-        metricas_teste = calcular_metricas(y_test, y_pred_test, nomes_gases=KATSER_GASES)
+        # Desnormaliza antes de calcular métricas para obter MAE/RMSE em escala original
+        y_true_orig = scaler.inverse_transform(y_test) if scaler is not None else y_test
+        y_pred_orig = scaler.inverse_transform(y_pred_test) if scaler is not None else y_pred_test
+        metricas_teste = calcular_metricas(y_true_orig, y_pred_orig, nomes_gases=KATSER_GASES)
```

**Bloco de salvamento** (linhas 297–302): salvar diretamente no destino correto sem sobrescrever:
```diff
-    saida = METRICS_DIR / "lstm_test_results.json"
+    # Sempre salva com sufixo; o arquivo base só é sobrescrito se sufixo=""
+    saida = METRICS_DIR / f"lstm_test_results{sufixo}.json"
     with open(saida, "w", encoding="utf-8\") as f:
         json.dump(resultado_final, f, ensure_ascii=False, indent=2)
```

> [!WARNING]
> Para que o sufixo chegue em `avaliar_com_multiplas_seeds()`, precisamos adicioná-lo como parâmetro da função. Atualmente o sufixo é gerenciado no `run_lstm.py` após a chamada. Isso requer uma pequena refatoração.

**Opção mais simples (menor impacto)**: manter o sufixo no `run_lstm.py`, mas corrigir `_renomear_saidas()` para que ele renomeie (move) em vez de copiar, e faça o mesmo para o `.json`:

```diff
 def _renomear_saidas(sufixo: str) -> None:
     """Copia os arquivos padrão para versões com sufixo."""
     import shutil
     mapa = {
         METRICS_DIR / "lstm_test_results.json":
             METRICS_DIR / f"lstm_test_results{sufixo}.json",
         DATA_PROCESSED / "lstm_best_model.keras":
             DATA_PROCESSED / f"lstm_best_model{sufixo}.keras",
     }
     for origem, destino in mapa.items():
         if origem.exists():
-            shutil.copy2(origem, destino)
-            logger.info("Copiado %s → %s", origem.name, destino.name)
+            shutil.move(str(origem), str(destino))  # Move em vez de copiar
+            logger.info("Renomeado %s → %s", origem.name, destino.name)
```

---

### Correção 3 — multi_horizon_eval.py

#### [NEW] [multi_horizon_eval.py](file:///c:/Users/andriogabriel.eppin/.gemini/antigravity-ide/scratch/tcc-transformer-fault/src/lstm/multi_horizon_eval.py)

Script que:
1. Carrega `lstm_best_model_norm.keras` e o `ScalerPerGas` (refitado no treino, mesma lógica)
2. Seleciona N séries de teste aleatórias (ex: 100 séries)
3. Para cada horizonte h ∈ [1, 2, 4, 7, 14, 28, 42, 56, 70, 84, 98]:
   - Executa previsão recursiva
   - Calcula MAE, MAE%, e R² por gás em escala original
4. Determina horizonte máximo aceitável usando os critérios: R² médio ≥ 0.80, MAE% < 20%, e ponto de inflexão
5. Salva JSON de resultados + 2 gráficos de degradação (R² e MAE%)
6. Imprime no log o horizonte máximo aceitável e a equivalência em semanas para comparação com o artigo

---

## Plano de Execução

| Passo | Ação | Onde | Tempo estimado |
|---|---|---|---|
| 1 | Recuperar JSON sem norm do Git | Terminal local | 2 min |
| 2 | Corrigir `trainer.py` — desnormalizar antes de `calcular_metricas()` | Código local | 15 min |
| 3 | Corrigir `run_lstm.py` — `_renomear_saidas()` usa move em vez de copy | Código local | 5 min |
| 4 | Criar `multi_horizon_eval.py` (11 horizontes, critérios de corte, 2 gráficos) | Código local | 45 min |
| 5 | Commit + push das correções | Terminal local | 5 min |
| 6 | Executar `--train-final --normalizar` de novo no Colab | Colab (GPU) | ~40 min |
| 7 | Executar `multi_horizon_eval.py` no Colab | Colab (GPU) | ~30 min |
| 8 | Baixar resultados + analisar degradação + comparar com artigo | Local | 20 min |

> [!NOTE]
> O passo 7 agora é mais demorado (~30 min) porque testa 11 horizontes até h=98 (7 semanas), com previsão recursiva para cada. Ainda assim é viável porque não retreina o modelo — apenas faz inferência.

> [!IMPORTANT]
> **Após esta etapa (Correções 1–3)**, a integração com o IGA-XGBoost para medir acurácia de classificação por horizonte será planejada como um **plano separado**. Isso permitirá replicar a análise equivalente à Tabela IX do artigo de referência.

## Decisões Tomadas

| # | Decisão |
|---|---|
| 1 | **Resultado oficial no TCC** → usar **5 seeds** (mesmo protocolo do treinamento principal) |
| 2 | **Desnormalização aplicada nos gráficos** → gráficos em escala original (ppm) + tudo salvo separadamente (normalizado e desnormalizado), sem perda de informação |
| 3 | **Threshold R² ≥ 0.80** → critério de corte confirmado para determinar horizonte máximo aceitável |
