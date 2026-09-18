# Fase 3 — Módulo LSTM (Previsão Temporal de Gases Dissolvidos)

Implementação do Estágio 1 do modelo híbrido: uma LSTM empilhada de 2 camadas que prevê a concentração futura de 4 gases dissolvidos (H2, CO, C2H4, C2H2) a partir de séries temporais históricas da base Katser.

## Contexto

- **Dados de entrada**: 3.000 séries temporais (1.785 treino, 315 validação, 900 teste) da base Katser et al. (2022), cada uma com 420 timesteps × 4 gases. Os valores já estão em escala pré-normalizada (faixa ~0–0.06), conforme pré-processamento original dos autores.
- **Tarefa**: Regressão multivariada — dada uma janela de `w` timesteps passados, prever o(s) próximo(s) `h` timestep(s) dos 4 gases.
- **Objetivo**: Gerar previsões que alimentarão o Grupo 3 da Engenharia de Atributos (Fase 4), para uso posterior pelo classificador IGA-XGBoost (Fase 5).
- **Referência no TCC**: Seção 3.5 — arquitetura empilhada de 2 camadas LSTM, otimizador Adam, early stopping.

---

## Decisões de Design

> [!NOTE]
> Decisões já consolidadas a partir do HANDOFF_PROMPT e das fases anteriores:
>
> 1. **4 gases, não 7**: A LSTM prevê apenas H2, CO, C2H4, C2H2 (os disponíveis na base Katser). Os 3 gases restantes (CH4, C2H6, CO2) da base de classificação entram apenas como Grupo 1 (observados) na Fase 4.
> 2. **Janela `w` experimental**: Testar `w ∈ {10, 20, 30, 50}` (cf. `JANELAS_CANDIDATAS` em `config.py`). Selecionar o melhor `w` por MAE no conjunto de validação.
> 3. **Horizonte `h=1`**: Prever 1 passo à frente (próximo timestep = 12h). Suficiente para gerar o atributo "previsão futura" do Grupo 3.
> 4. **Seed `RANDOM_SEED=42`**: Fixar em TensorFlow, NumPy e Python para reprodutibilidade.
> 5. **Dados já pré-normalizados**: Os valores da base Katser estão na faixa ~0–0.06 (pré-normalização feita pelos autores originais). **Não** aplicar normalização adicional por padrão, mas implementar MinMaxScaler opcional per-gas como experimento.
> 6. **TensorFlow 2.16.1**: Versão fixada em `requirements.txt`.

---

## Open Questions

> [!IMPORTANT]
> **Normalização adicional per-gas**: Os 4 gases têm escalas diferentes dentro da faixa pré-normalizada (CO: max ~0.057 vs C2H2: max ~0.0007 — diferença de ~80x). Uma normalização MinMaxScaler per-gas (fit no treino, transform em val/teste) poderia ajudar a LSTM a tratar todos os gases com importância similar. **Proposta**: implementar como flag configurável e comparar no experimento de janelas.

> [!IMPORTANT]
> **Múltiplas seeds**: O checklist de validação (`validation_checklist.md`, item 2) exige reportar média ± desvio padrão sobre múltiplas execuções. **Proposta**: Executar o treinamento final com 5 seeds diferentes (`[42, 123, 456, 789, 2024]`) e reportar estatísticas agregadas. Rodada inicial de seleção de `w` usa apenas seed=42 para economizar tempo.

---

## Proposed Changes

Os arquivos estão organizados por responsabilidade funcional. Dependências: Componente 1 → Componentes 2, 3 → Componente 4 → Componente 5.

---

### Componente 1: Atualização do Config

#### [MODIFY] [config.py](file:///c:/backup/tcc-transformer-fault/src/config.py)

Adicionar constantes da Fase 3:

```python
# ---------------------------------------------------------------------------
# Parâmetros da LSTM (Fase 3)
# ---------------------------------------------------------------------------
LSTM_UNITS = 64               # Unidades por camada LSTM
LSTM_CAMADAS = 2              # Número de camadas empilhadas (Seção 3.5 do TCC)
LSTM_DROPOUT = 0.2            # Dropout entre camadas (regularização)
LSTM_HORIZONTE = 1            # Passos à frente (h)
LSTM_EPOCHS_MAX = 200         # Máximo de épocas (early stopping cortará antes)
LSTM_BATCH_SIZE = 64          # Batch size
LSTM_LEARNING_RATE = 0.001    # Learning rate do Adam
LSTM_PATIENCE = 15            # Early stopping: épocas sem melhoria no val_loss
LSTM_MIN_DELTA = 1e-6         # Melhoria mínima para resetar o patience

# Seeds para avaliação com múltiplas execuções (item 2 do validation_checklist)
SEEDS_AVALIACAO = [42, 123, 456, 789, 2024]
```

---

### Componente 2: Módulo do Modelo LSTM

#### [NEW] [model.py](file:///c:/backup/tcc-transformer-fault/src/lstm/model.py)

Responsabilidade: Construir e compilar o modelo Keras.

1. **`construir_modelo(w, n_features=4)`**:
   - Input: `(w, n_features)` — janela temporal.
   - Camada 1: `LSTM(LSTM_UNITS, return_sequences=True)` — retorna sequência para empilhamento.
   - Dropout: `Dropout(LSTM_DROPOUT)`.
   - Camada 2: `LSTM(LSTM_UNITS, return_sequences=False)` — retorna apenas o último hidden state.
   - Dropout: `Dropout(LSTM_DROPOUT)`.
   - Output: `Dense(n_features)` — prevê os 4 gases no próximo timestep.
   - Compilação: `Adam(learning_rate=LSTM_LEARNING_RATE)`, `loss='mse'`, `metrics=['mae']`.

2. **`fixar_seeds(seed)`**: Fixa `random.seed()`, `np.random.seed()`, `tf.random.set_seed()` e `PYTHONHASHSEED` para reprodutibilidade total.

> [!NOTE]
> A arquitetura é deliberadamente simples (2 camadas LSTM + Dense) conforme especificado na Seção 3.5 do TCC. A complexidade do sistema está no pipeline híbrido (LSTM → IGA-XGBoost), não na LSTM individual.

---

### Componente 3: Módulo de Dados (DataLoader)

#### [NEW] [data_loader.py](file:///c:/backup/tcc-transformer-fault/src/lstm/data_loader.py)

Responsabilidade: Carregar os `.npz` da Fase 2, aplicar janelamento e preparar datasets para Keras.

1. **`carregar_splits()`**: Carrega `katser_train.npz`, `katser_val.npz`, `katser_test.npz` e retorna os arrays de séries e labels.

2. **`preparar_datasets(w, h=1, normalizar=False)`**:
   - Usa `criar_dataset_janelado()` de `src.preprocessing.windowing` para gerar pares (X, y) para cada split.
   - Se `normalizar=True`: fita um `MinMaxScaler` per-gas nos dados de treino (flatten temporal) e aplica a mesma transformação em val/teste. Retorna o scaler junto.
   - Retorna: `(X_train, y_train, X_val, y_val, X_test, y_test, scaler_or_None)`.

**Shapes esperados** (exemplo com `w=20`, `h=1`):
| Split | Séries | Amostras por série | Total amostras | Shape X | Shape y |
|---|---|---|---|---|---|
| Treino | 1.785 | 420 − 20 − 1 + 1 = 400 | 714.000 | (714000, 20, 4) | (714000, 4) |
| Validação | 315 | 400 | 126.000 | (126000, 20, 4) | (126000, 4) |
| Teste | 900 | 400 | 360.000 | (360000, 20, 4) | (360000, 4) |

---

### Componente 4: Módulo de Treinamento

#### [NEW] [trainer.py](file:///c:/backup/tcc-transformer-fault/src/lstm/trainer.py)

Responsabilidade: Treinar o modelo com early stopping e salvar checkpoints.

1. **`treinar_modelo(w, seed=42, normalizar=False)`**:
   - Fixa seeds via `fixar_seeds(seed)`.
   - Prepara dados com `preparar_datasets(w, normalizar=normalizar)`.
   - Constrói modelo com `construir_modelo(w)`.
   - Callbacks:
     - `EarlyStopping(monitor='val_loss', patience=LSTM_PATIENCE, min_delta=LSTM_MIN_DELTA, restore_best_weights=True)` — restaura pesos do melhor epoch.
     - `ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=1e-6)` — reduz LR quando estagna.
     - `ModelCheckpoint(filepath, monitor='val_loss', save_best_only=True)` — salva melhor modelo.
   - Treina com `model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=LSTM_EPOCHS_MAX, batch_size=LSTM_BATCH_SIZE, callbacks=[...])`.
   - Retorna: `(model, history, scaler_or_None)`.

2. **`buscar_melhor_janela(janelas=JANELAS_CANDIDATAS)`**:
   - Loop sobre `w ∈ {10, 20, 30, 50}`.
   - Para cada `w`: treina com seed=42, avalia no **validação** (não no teste!).
   - Calcula MAE e RMSE por gás e agregado.
   - Salva resultados comparativos em `reports/metrics/lstm_window_search.json`.
   - Retorna o `w` com menor MAE agregado na validação.

3. **`avaliar_com_multiplas_seeds(w, seeds=SEEDS_AVALIACAO)`**:
   - Treina o modelo `len(seeds)` vezes com o `w` selecionado.
   - Para cada seed: avalia no **teste oficial** (900 séries).
   - Calcula MAE e RMSE por gás: média ± desvio padrão.
   - Salva em `reports/metrics/lstm_test_results.json`.

---

### Componente 5: Módulo de Avaliação e Visualização

#### [NEW] [evaluator.py](file:///c:/backup/tcc-transformer-fault/src/lstm/evaluator.py)

Responsabilidade: Métricas detalhadas e gráficos para o relatório.

1. **`calcular_metricas(y_true, y_pred, nomes_gases=KATSER_GASES)`**:
   - MAE por gás + MAE agregado.
   - RMSE por gás + RMSE agregado.
   - R² por gás (informativo, para contextualizar no texto).
   - Retorna dict estruturado.

2. **`plotar_curvas_treinamento(history, w, seed, destino)`**:
   - Gráfico de loss (treino vs. validação) ao longo das épocas.
   - Salva em `reports/figures/lstm_loss_w{w}_seed{seed}.png`.

3. **`plotar_previsoes_amostra(y_true, y_pred, nomes_gases, n_series=3, destino=...)`**:
   - Seleciona `n_series` séries aleatórias do teste.
   - Plota valor real vs. previsto para cada gás, em subplots.
   - Salva em `reports/figures/lstm_predictions_sample.png`.

4. **`plotar_comparacao_janelas(resultados_janelas, destino)`**:
   - Gráfico de barras agrupadas: MAE e RMSE por `w`, por gás.
   - Salva em `reports/figures/lstm_window_comparison.png`.

5. **`plotar_distribuicao_erros(y_true, y_pred, nomes_gases, destino)`**:
   - Histograma de erros (residuais) por gás.
   - Salva em `reports/figures/lstm_error_distribution.png`.

---

### Componente 6: Script Orquestrador

#### [NEW] [run_lstm.py](file:///c:/backup/tcc-transformer-fault/src/lstm/run_lstm.py)

Script de entrada que executa todo o pipeline da Fase 3:

```bash
python -m src.lstm.run_lstm
```

**Fluxo de execução**:

1. **Busca de `w` ótimo** (`--search-window` ou default):
   - Treina para cada `w ∈ {10, 20, 30, 50}` com seed=42.
   - Avalia no **validação**.
   - Seleciona `w*` com menor MAE agregado.
   - Gera gráfico comparativo.

2. **Treinamento final com múltiplas seeds** (`--train-final`):
   - Usa `w*` selecionado.
   - Treina 5 vezes (seeds: 42, 123, 456, 789, 2024).
   - Avalia cada execução no **teste oficial** (900 séries).
   - Reporta média ± desvio padrão.
   - Salva melhor modelo em `data/processed/lstm_best_model.keras`.

3. **Geração de previsões para a Fase 4** (`--generate-predictions`):
   - Carrega melhor modelo.
   - Gera previsões 1-passo-à-frente para o dataset de classificação (Fase 4 consumirá essas previsões como atributos do Grupo 3).

Flags de CLI:
- `--search-window` — executa apenas o passo 1.
- `--train-final` — executa apenas o passo 2 (requer que `w*` já tenha sido selecionado).
- `--generate-predictions` — executa apenas o passo 3.
- Sem flags — executa 1 → 2 → gráficos/relatórios.

---

### Componente 7: Testes Unitários

#### [NEW] [test_lstm.py](file:///c:/backup/tcc-transformer-fault/tests/test_lstm.py)

Testes rápidos para validar integridade do pipeline:

1. **`test_modelo_shapes`**: Constrói modelo com `w=10`, verifica output shape `(None, 4)`.
2. **`test_modelo_treina_sem_erro`**: Treina 2 épocas com dados sintéticos pequenos, verifica que loss diminui.
3. **`test_janelamento_consistente`**: Verifica que `criar_dataset_janelado` produz shapes corretos para `w=20`.
4. **`test_reproducibilidade_seed`**: Treina 2x com mesma seed, verifica que o loss final é idêntico.
5. **`test_metricas`**: Verifica que `calcular_metricas` retorna MAE, RMSE, R² por gás.

---

## Saídas esperadas

| Arquivo | Destino | Descrição |
|---|---|---|
| `lstm_window_search.json` | `reports/metrics/` | MAE/RMSE por `w` e por gás (validação) |
| `lstm_test_results.json` | `reports/metrics/` | MAE/RMSE média ± σ no teste (5 seeds) |
| `lstm_best_model.keras` | `data/processed/` | Melhor modelo treinado (para Fase 4) |
| `lstm_best_config.json` | `data/processed/` | `w*`, seed, normalização, hiperparâmetros |
| `lstm_training_history.json` | `reports/metrics/` | Histórico de loss/mae por época (melhor run) |
| `lstm_loss_w*.png` | `reports/figures/` | Curvas de treinamento |
| `lstm_window_comparison.png` | `reports/figures/` | Comparação de janelas |
| `lstm_predictions_sample.png` | `reports/figures/` | Previsões vs. real (amostra) |
| `lstm_error_distribution.png` | `reports/figures/` | Distribuição de erros por gás |

---

## Verification Plan

### Automated Tests

```bash
# 1. Rodar testes unitários
python -m pytest tests/test_lstm.py -v

# 2. Busca de janela (seed=42, ~30-60 min dependendo da GPU)
python -m src.lstm.run_lstm --search-window

# 3. Treinamento final com 5 seeds (~2-3h)
python -m src.lstm.run_lstm --train-final
```

### Manual Verification

Aplicação dos itens relevantes do `validation_checklist.md`:

- **Item 1 (dado nunca visto)**: Conferir que as métricas finais são reportadas exclusivamente no teste oficial (900 séries), nunca usado durante o treinamento ou seleção de `w`.
- **Item 2 (múltiplas seeds)**: Conferir que `lstm_test_results.json` contém 5 runs e reporta média ± σ.
- **Item 5 (plausibilidade)**: Conferir que os erros de previsão (MAE) estão na mesma ordem de grandeza dos valores dos gases (escala ~0.001–0.05), não absurdamente altos nem suspeitosamente próximos de zero.
- **Item 7 (faixa plausível)**: Comparar MAE/RMSE contra os resultados do próprio Katser et al. (2022) para contextualizar — eles reportam anomaly detection, não previsão pura, mas a magnitude dos erros deve ser plausível.
- **Item 8 (vazamento)**: Conferir que o scaler (se usado) foi fitado apenas no treino; que o teste oficial nunca participou de nenhuma decisão de seleção (nem de `w`, nem de hiperparâmetros).
