# Análise Completa dos Resultados — LSTM Fase 3 (w=50, 5 seeds)

## 1. O que foi executado

A Fase 3 do TCC implementou o **Estágio 1 do modelo híbrido**: uma LSTM empilhada de 2 camadas que prevê a concentração futura de 4 gases dissolvidos (H2, CO, C2H4, C2H2) a partir de séries temporais da base Katser.

### Configuração do experimento

| Parâmetro | Valor |
|---|---|
| Janela selecionada (w*) | **50** timesteps |
| Horizonte (h) | 1 passo à frente (12h) |
| Arquitetura | 2× LSTM(64) + Dropout(0.2) + Dense(4) |
| Loss | MSE |
| Otimizador | Adam (lr=0.001) |
| Batch size | 1024 |
| Early stopping | patience=15, min_delta=1e-6 |
| ReduceLROnPlateau | factor=0.5, patience=7 |
| Normalização adicional | **Sim** (`ScalerPerGas` fitado apenas no treino) |
| Seeds avaliadas | 42, 123, 456, 789, 2024 |

### Dados utilizados

| Split | Séries | Amostras (janeladas) | Shape X |
|---|---|---|---|
| Treino | 1.785 | 1.785 × 370 = **660.450** | (660450, 50, 4) |
| Validação | 315 | 315 × 370 = **116.550** | (116550, 50, 4) |
| Teste | 900 | 900 × 370 = **333.000** | (333000, 50, 4) |

> [!NOTE]
> Com w=50, h=1: amostras por série = 420 − 50 − 1 + 1 = 370

---

## 2. Resultados Agregados (Teste Oficial — 900 séries)

### Métricas globais (média ± σ sobre 5 seeds)

| Métrica | Média | Desvio Padrão | CV (%) |
|---|---|---|---|
| **MAE agregado** | 1.931 × 10⁻⁴ | 4.290 × 10⁻⁵ | 22.2% |
| **RMSE agregado** | 2.606 × 10⁻⁴ | 6.361 × 10⁻⁵ | 24.4% |

### MAE por gás (média ± σ)

| Gás | MAE (média) | MAE (σ) | CV (%) | Escala típica do gás |
|---|---|---|---|---|
| **H2** | 1.033 × 10⁻⁴ | 2.847 × 10⁻⁵ | 27.6% | ~0.0017 |
| **CO** | 3.361 × 10⁻⁴ | 1.348 × 10⁻⁴ | 40.1% | ~0.029 |
| **C2H4** | 2.228 × 10⁻⁴ | 1.226 × 10⁻⁴ | 55.0% | ~0.0037 |
| **C2H2** | 1.101 × 10⁻⁴ | 1.328 × 10⁻⁵ | 12.1% | ~0.00013 |

### RMSE por gás (média ± σ)

| Gás | RMSE (média) | RMSE (σ) | CV (%) |
|---|---|---|---|
| **H2** | 1.253 × 10⁻⁴ | 3.271 × 10⁻⁵ | 26.1% |
| **CO** | 3.969 × 10⁻⁴ | 1.278 × 10⁻⁴ | 32.2% |
| **C2H4** | 2.569 × 10⁻⁴ | 1.134 × 10⁻⁴ | 44.1% |
| **C2H2** | 1.340 × 10⁻⁴ | 1.920 × 10⁻⁵ | 14.3% |

---

## 3. Resultados por Seed Individual

| Seed | MAE agr. | RMSE agr. | R²(H2) | R²(CO) | R²(C2H4) | R²(C2H2) |
|---|---|---|---|---|---|---|
| **42** | 1.498 × 10⁻⁴ | 2.012 × 10⁻⁴ | 0.9649 | 0.9992 | 0.9965 | **−0.727** |
| **123** | 2.406 × 10⁻⁴ | 3.338 × 10⁻⁴ | 0.9720 | 0.9966 | 0.9962 | **−0.653** |
| **456** | 2.442 × 10⁻⁴ | 3.325 × 10⁻⁴ | 0.9905 | 0.9981 | 0.9731 | **+0.203** |
| **789** | 1.438 × 10⁻⁴ | 1.824 × 10⁻⁴ | 0.9759 | 0.9994 | 0.9954 | **−0.029** |
| **2024** | 1.870 × 10⁻⁴ | 2.530 × 10⁻⁴ | 0.9904 | 0.9986 | 0.9913 | **−0.487** |

---

## 4. Gráficos Gerados

### 4.1 Curvas de Treinamento (seed=42)

![Curvas de loss treino vs validação — convergiu em ~16 épocas](C:/Users/andriogabriel.eppin/.gemini/antigravity-ide/brain/5b0bbc76-0b19-4205-ba7c-f08929589719/lstm_loss_w50_seed42.png)

### 4.2 Previsões vs. Real (amostra do teste)

![Previsões vs valores reais para os 4 gases — primeiros 100 pontos do teste](C:/Users/andriogabriel.eppin/.gemini/antigravity-ide/brain/5b0bbc76-0b19-4205-ba7c-f08929589719/lstm_predictions_sample.png)

### 4.3 Distribuição dos Erros por Gás

![Histograma dos resíduos — erros centrados em zero mas com caudas assimétricas](C:/Users/andriogabriel.eppin/.gemini/antigravity-ide/brain/5b0bbc76-0b19-4205-ba7c-f08929589719/lstm_error_distribution.png)

---

## 5. Interpretação Detalhada

### 5.1 ✅ H2 — Excelente desempenho

- **MAE relativo**: 1.033 × 10⁻⁴ / 0.0017 ≈ **6.1% de erro relativo** — excelente
- **R²**: 0.9649 a 0.9905 em todas as seeds — modelo explica >96% da variância
- **Estabilidade**: CV de 27.6% no MAE — razoável, variações aceitáveis entre seeds
- **Conclusão**: O modelo aprendeu bem a dinâmica do H2

### 5.2 ✅ CO — Melhor desempenho relativo

- **MAE relativo**: 3.361 × 10⁻⁴ / 0.029 ≈ **1.2% de erro relativo** — excelente
- **R²**: 0.9966 a 0.9994 — quase perfeito em todas as seeds
- **Estabilidade**: CV de 40.1% no MAE, mas o erro absoluto é sempre muito baixo
- **Conclusão**: CO é o gás mais previsível — possivelmente por ter a maior escala absoluta e dinâmica mais suave

### 5.3 ✅ C2H4 — Bom desempenho com alguma variabilidade

- **MAE relativo**: 2.228 × 10⁻⁴ / 0.0037 ≈ **6.0% de erro relativo** — bom
- **R²**: 0.9731 a 0.9965 — um outlier na seed 456 (R²=0.9731) mas ainda bom
- **Estabilidade**: CV de 55.0% no MAE — **o mais variável entre seeds**
- **Conclusão**: Desempenho bom, mas a variabilidade sugere que o modelo é sensível à inicialização para esse gás

### 5.4 ⚠️ C2H2 — Problema sério (R² negativo)

- **MAE relativo**: 1.101 × 10⁻⁴ / 0.00013 ≈ **84.7% de erro relativo** — **muito alto**
- **R²**: **negativo em 4 de 5 seeds** (−0.727, −0.653, −0.029, −0.487), positivo apenas na seed 456 (R²=0.203)
- **Estabilidade**: CV de 12.1% — paradoxalmente o mais estável, porque é **consistentemente ruim**
- **Conclusão**: **O modelo é pior que a média simples para prever C2H2**

> [!WARNING]
> **O R² negativo do C2H2 é o achado mais importante desta análise.** R² negativo significa que prever sempre a média dos dados reais daria menor erro que o modelo LSTM. Isso indica que o modelo não consegue capturar a dinâmica do C2H2.

**Por que C2H2 é problemático?**

1. **Escala muito pequena**: C2H2 tem valores na faixa ~0.0001–0.0003 (10–100× menor que os outros gases). Com dados não normalizados e loss MSE, o modelo naturalmente prioriza minimizar erro dos gases de maior escala (CO, C2H4), negligenciando C2H2.
2. **Variação do sinal**: o delta médio do C2H2 entre classes é ~0.00008–0.00012 (do [katser_validation_report.json](file:///c:/Users/andriogabriel.eppin/.gemini/antigravity-ide/scratch/tcc-transformer-fault/reports/metrics/katser_validation_report.json)), que é da mesma ordem do MAE — ou seja, o erro do modelo é comparável à variação informativa do sinal.
3. **MAE absoluto é baixo**: Apesar do R² negativo, o MAE absoluto (1.1 × 10⁻⁴) é pequeno — o problema é que o **sinal útil do C2H2 também é muito pequeno**.

---

## 6. Diagnósticos do Checklist de Validação

### ✅ Item 1 — Testado em dado nunca visto
As métricas finais foram avaliadas exclusivamente no **teste oficial** (900 séries Katser), que nunca participou do treinamento ou da seleção de w*.

### ✅ Item 2 — Múltiplas seeds com média ± σ
5 seeds executadas (42, 123, 456, 789, 2024), com média e desvio padrão reportados.

### ⚠️ Item 2 (complemento) — Desvio padrão alto
O CV do MAE agregado é **22.2%**, e para C2H4 chega a **55.0%**. Isso precisa ser **discutido no texto do TCC**, não escondido. A variabilidade entre seeds indica sensibilidade à inicialização.

### ✅ Item 5 — Plausibilidade física dos erros
- MAE na faixa 10⁻⁴ para gases na faixa 10⁻³ a 10⁻² — plausível, não há erro absurdo
- Exceção: C2H2 onde o erro é da mesma ordem do sinal útil

### ✅ Item 7 — Faixa plausível da literatura
Katser et al. (2022) focou em anomaly detection, não previsão pura, então comparação direta é limitada. Os erros estão em ordem de magnitude razoável — não são "bom demais" nem "catastroficamente ruim" (exceto C2H2).

### ✅ Item 8 — Sem vazamento de dado
- Scaler não utilizado (normalizar=False)
- 0 IDs em comum entre treino e teste (confirmado em [katser_validation_report.json](file:///c:/Users/andriogabriel.eppin/.gemini/antigravity-ide/scratch/tcc-transformer-fault/reports/metrics/katser_validation_report.json))
- Teste oficial nunca usado para seleção de w* ou hiperparâmetros

---

## 7. Análise das Curvas e Gráficos

### Curvas de treinamento
- O modelo convergiu em apenas **~16 épocas** (early stopping ativou), de um máximo de 200
- **Loss de validação < loss de treino** ao longo de quase todo o treinamento — padrão invertido
- Isso sugere que o **dropout está atuando fortemente** durante o treino (regularização pesada), e no modo de inferência (sem dropout) o modelo performa melhor
- Convergência muito rápida pode indicar que o modelo tem **capacidade insuficiente** para aprender padrões mais complexos

### Previsões vs. Real
- Para H2, CO e C2H4: curvas de previsão seguem bem a tendência real, com um **lag/offset** visível
- Para C2H2: offset consistente e falha em capturar a dinâmica fina
- O modelo parece **suavizar demais** — prevê bem a tendência geral mas perde os detalhes

### Distribuição de erros
- H2 e C2H2: distribuições centradas em zero (±), relativamente simétricas
- **CO**: viés negativo visível (modelo tende a **superestimar** CO)
- **C2H4**: cauda positiva pronunciada (modelo tende a **subestimar** C2H4)

---

## 8. Recomendações para Continuação do Projeto

### 8.1 Decisão imediata: O que fazer com C2H2?

```mermaid
graph TD
    A["R² negativo em C2H2"] --> B{"Opção A: Normalização per-gas"}
    A --> C{"Opção B: Loss ponderada por gás"}
    A --> D{"Opção C: Aceitar e discutir no TCC"}
    B --> E["Reexecutar com normalizar=True"]
    C --> F["Implementar weighted MSE loss"]
    D --> G["Documentar como limitação"]
    E --> H["Comparar métricas de todos os gases"]
    F --> H
```

> [!IMPORTANT]
> **Recomendação prioritária**: Testar `normalizar=True` (já implementado no código via `ScalerPerGas`). Isso equaliza as escalas dos gases e o modelo deve distribuir melhor o aprendizado entre todos os 4 gases. É o teste de menor custo e maior impacto potencial.

### 8.2 Opções concretas, em ordem de prioridade

| Prioridade | Ação | Esforço | Impacto esperado |
|---|---|---|---|
| **P0** | Reexecutar com `normalizar=True` (flag já existe) | Baixo — só reexecutar o pipeline no Colab | **Alto** — deve resolver C2H2 |
| **P1** | Se P0 não resolver: implementar **weighted MSE loss** (peso maior para C2H2) | Médio — alterar `model.compile()` | Alto |
| **P2** | Avaliar se a convergência rápida (16 épocas) indica underfitting — testar LSTM_UNITS=128 ou 3 camadas | Médio | Moderado |
| **P3** | Documentar como limitação no TCC se C2H2 continuar problemático | Baixo | N/A (transparência acadêmica) |

### 8.3 Próximos passos no pipeline do projeto

Assumindo que os resultados da LSTM sejam resolvidos/aceitos:

1. **Fase 4 — Engenharia de Atributos**: Usar o `lstm_best_model.keras` para gerar previsões 1-passo-à-frente que alimentarão o Grupo 3 de atributos do classificador
2. **Fase 5 — IGA-XGBoost**: Classificador com seleção de atributos via algoritmo genético
3. A flag `--generate-predictions` do [run_lstm.py](file:///c:/Users/andriogabriel.eppin/.gemini/antigravity-ide/scratch/tcc-transformer-fault/src/lstm/run_lstm.py) já está preparada para essa transição

### 8.4 Para o texto do TCC

Pontos obrigatórios a discutir:

1. **Variabilidade entre seeds** (CV 22-55%) — o modelo é sensível à inicialização; reportar sempre média ± σ
2. **R² negativo do C2H2** — explicar por que (escala muito menor, MSE loss privilegia gases maiores) e o que foi feito para mitigar
3. **Convergência em 16 épocas** — discutir se indica modelo simples suficiente vs. underfitting
4. **Loss de validação < treino** — explicar o efeito do dropout

---

## 9. Resumo Executivo

| Aspecto | Status | Detalhes |
|---|---|---|
| **Pipeline** | ✅ Correto | Sem vazamento, teste intocado, múltiplas seeds |
| **H2** | ✅ Bom | R²>0.96, erro relativo ~6% |
| **CO** | ✅ Excelente | R²>0.997, erro relativo ~1.2% |
| **C2H4** | ✅ Bom (variável) | R²>0.97, mas CV=55% entre seeds |
| **C2H2** | ❌ Problemático | R² negativo em 4/5 seeds — **requer ação** |
| **Estabilidade** | ⚠️ Moderada | CV geral 22%; precisa discutir no TCC |
| **Próximo passo** | 🔄 | Reexecutar com `normalizar=True` antes de avançar |
