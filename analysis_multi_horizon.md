# Análise dos Resultados Multi-Horizonte LSTM

## 1. Resumo dos Resultados

| h (passos) | Horas | Semanas | R² médio | MAE-pct médio | Status |
|---|---|---|---|---|---|
| 1 | 12 | 0.07 | **0.9996** | ~0.9% | ✅ |
| 2 | 24 | 0.14 | **0.9996** | ~1.0% | ✅ |
| 4 | 48 | 0.29 | **0.9995** | ~1.0% | ✅ |
| 7 | 84 | 0.5 | **0.9993** | ~1.2% | ✅ |
| 14 | 168 | 1.0 | **0.9987** | ~1.7% | ✅ |
| 28 | 336 | 2.0 | **0.9963** | ~2.3% | ✅ |
| 42 | 504 | 3.0 | **0.9837** | ~5.7% | ✅ |
| 56 | 672 | 4.0 | **0.9691** | ~7.8% | ✅ |
| 70 | 840 | 5.0 | **0.9485** | ~10.0% | ✅ |
| 84 | 1008 | 6.0 | **0.9207** | ~12.4% | ✅ |
| 98 | 1176 | 7.0 | **0.8846** | ~14.9% | ✅ |

> [!IMPORTANT]
> **Todos os 11 horizontes testados estão acima do threshold R² ≥ 0.80.**
> O programa reportou h=98 como "horizonte máximo aceitável" porque **esse era o último horizonte na lista pré-definida**, não porque houve uma queda abaixo do threshold.

---

## 2. Por que parou em h=98?

A lista de horizontes está hardcoded na [linha 65 do multi_horizon_eval.py](file:///c:/Users/andriogabriel.eppin/.gemini/antigravity-ide/scratch/tcc-transformer-fault/src/lstm/multi_horizon_eval.py#L65):

```python
HORIZONTES: list[int] = [1, 2, 4, 7, 14, 28, 42, 56, 70, 84, 98]
```

O script avalia **apenas esses horizontes** e depois seleciona o maior onde R² ≥ 0.80 ([`_determinar_horizonte_maximo()`](file:///c:/Users/andriogabriel.eppin/.gemini/antigravity-ide/scratch/tcc-transformer-fault/src/lstm/multi_horizon_eval.py#L348-L362)). Como h=98 ainda tem R²=0.8846, o resultado correto é:

> **Horizonte máximo aceitável = h=98 (último testado)** — o modelo **não atingiu** o threshold de 0.80 ainda, portanto pode ir mais longe.

**Não há nada de errado.** O script simplesmente não testou horizontes além de h=98.

---

## 3. Verificação de Vazamento de Dados (Data Leakage)

### ✅ Scaler fitado apenas no treino
[`data_loader.py` L164-168](file:///c:/Users/andriogabriel.eppin/.gemini/antigravity-ide/scratch/tcc-transformer-fault/src/lstm/data_loader.py#L164-L168):
```python
scaler = ScalerPerGas().fit(s_treino)     # fit só no treino
s_treino = scaler.transform(s_treino)
s_val    = scaler.transform(s_val)        # transform no val
s_teste  = scaler.transform(s_teste)      # transform no teste
```

### ✅ Dados de teste nunca usados para seleção de w*
[`buscar_melhor_janela()`](file:///c:/Users/andriogabriel.eppin/.gemini/antigravity-ide/scratch/tcc-transformer-fault/src/lstm/trainer.py#L132-L198) avalia apenas no conjunto de **validação** (L169-174).

### ✅ Multi-horizonte usa séries de teste independentes
[`avaliar_multiplos_horizontes()`](file:///c:/Users/andriogabriel.eppin/.gemini/antigravity-ide/scratch/tcc-transformer-fault/src/lstm/multi_horizon_eval.py#L219-L345):
- Carrega `s_teste` via `carregar_splits()` (L233)
- Aplica `scaler.transform(s_teste)` com scaler fitado no treino (L284-285)
- Amostra 200 séries por seed com RNG controlado (L145-148)

### ✅ Retreinamento por seed é independente
Para **cada horizonte**, o modelo é retreinado do zero com cada seed via `treinar_modelo()` (L282). Não há reutilização de pesos entre horizontes.

### ✅ R² invariante à escala confirma consistência
No `lstm_test_results_norm.json`, o R² por seed bate exatamente com o `lstm_test_results.json` — prova de que o `inverse_transform` é só uma transformação linear e não altera o R².

### ⚠️ Ponto de atenção (não é vazamento, mas vale notar)
O R² no multi-horizonte é calculado sobre uma amostra de 200 séries com **pontos de início aleatórios** (L170), enquanto o R² do teste h=1 é calculado sobre **todas** as 333.000 amostras janeladas. Os valores podem diferir ligeiramente por causa da amostragem, mas isso não constitui vazamento.

**Conclusão: NÃO há vazamento de dados. O pipeline está correto.**

---

## 4. Degradação observada (gráficos)

![Degradação do R² por horizonte](file:///c:/Users/andriogabriel.eppin/.gemini/antigravity-ide/scratch/tcc-transformer-fault/reports/figures/lstm_multi_horizon_r2_norm.png)

![Degradação do MAE-pct por horizonte](file:///c:/Users/andriogabriel.eppin/.gemini/antigravity-ide/scratch/tcc-transformer-fault/reports/figures/lstm_multi_horizon_mae_pct_norm.png)

A degradação é **monotônica e suave** — comportamento esperado para previsão recursiva. Nenhum ponto anômalo ou salto que indicaria vazamento ou bug.

---

## 5. Posso continuar de onde parou?

**Sim!** O script já tem **checkpoint incremental** ([L236-247](file:///c:/Users/andriogabriel.eppin/.gemini/antigravity-ide/scratch/tcc-transformer-fault/src/lstm/multi_horizon_eval.py#L236-L247) e [L267-269](file:///c:/Users/andriogabriel.eppin/.gemini/antigravity-ide/scratch/tcc-transformer-fault/src/lstm/multi_horizon_eval.py#L267-L269)):

```python
# Ao iniciar, carrega progresso anterior:
if json_path.exists():
    resultados = json.load(f)
    
# Para cada horizonte:
if str(h) in resultados["por_horizonte"]:
    logger.info("... [JA CONCLUIDO] ...")
    continue  # ← pula horizontes já avaliados
```

### O que precisa mudar

Basta **adicionar novos horizontes à lista `HORIZONTES`** e rodar novamente. Os horizontes 1-98 serão pulados automaticamente.

Sugestão de horizontes adicionais para encontrar o ponto de corte de R² ≤ 0.80:

```python
HORIZONTES: list[int] = [1, 2, 4, 7, 14, 28, 42, 56, 70, 84, 98, 112, 126, 140, 154, 168]
#                                                                    ↑ novos: 8-12 semanas
```

### Estimativa de tempo

**Extrapolando a taxa de degradação** (R² cai ~0.036 entre h=84 e h=98, ou ~0.0026/passo), o R² deve cruzar 0.80 por volta de:
- R² atual: 0.8846 em h=98
- Queda até 0.80: ~0.085
- Estimativa: h ≈ 130-140 passos (~1560-1680h ≈ 9.3-10 semanas)

**Tempo adicional estimado**: se cada horizonte com 5 seeds demora ~2h, seriam **~10-12h extras** (5 horizontes novos × ~2h/horizonte). Não precisa rodar os 24h inteiros de novo.

> [!TIP]
> O comando no Colab seria exatamente o mesmo:
> ```bash
> python -m src.lstm.multi_horizon_eval --normalizar
> ```
> Ele detecta o JSON existente e continua dos novos horizontes.
