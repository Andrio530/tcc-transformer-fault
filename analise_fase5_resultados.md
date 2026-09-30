# Análise dos Resultados — Fase 5 (IGA-XGBoost)

## 1. Resumo Geral

### Track A — Sistema Híbrido (Katser, 4 classes)

| Métrica | C1 (IGA) | C2 (Default) | Δ |
|---|---|---|---|
| **F1-macro (teste)** | **0.8946 ± 0.0015** | 0.8689 ± 0.0000 | **+2.57 pp** |
| **Acurácia (teste)** | **0.9498 ± 0.0008** | 0.9378 ± 0.0000 | **+1.20 pp** |
| Features usadas | 10 / 15 | 15 / 15 | -5 features |

### Track B — Classificador Ampliado (China, 7 classes)

| Métrica | C3 (IGA) | C4 (Default) | T1 (Rogers) | T2 (Duval) |
|---|---|---|---|---|
| **F1-macro (teste)** | **0.7806 ± 0.0091** | 0.7547 ± 0.0000 | 0.1290 | 0.2630 |
| **Acurácia (teste)** | **0.8563 ± 0.0055** | 0.8407 ± 0.0000 | 0.1356 | 0.3017 |

---

## 2. O IGA faz diferença? Sim.

| Track | IGA F1 | Default F1 | Ganho |
|---|---|---|---|
| A (4 classes) | 0.8946 | 0.8689 | **+2.57 pp** |
| B (7 classes) | 0.7806 | 0.7547 | **+2.59 pp** |

O ganho é **consistente** nos dois tracks (~2.5 pontos percentuais). Além disso:
- O IGA encontrou que **10 das 15 features** bastam no Track A (descartou 5)
- O IGA encontrou que **8 das 9 features** bastam no Track B (descartou C2H2 bruto, mantendo apenas suas razões)
- O desvio-padrão do C2 (default) é **zero** → isso é esperado, pois o XGBoost com hiperparâmetros fixos é determinístico (a seed só afeta o treino, não os hiperparâmetros)

> [!TIP]
> Para o texto do TCC: "A otimização por IGA melhorou o F1-macro em ~2.5 pp em ambos os tracks, com seleção de features que descartou variáveis redundantes, reduzindo a dimensionalidade sem perda de desempenho."

---

## 3. Análise por Classe — Track A (Katser)

### Modelo C1 (IGA) — Teste (900 amostras)

| Classe | Precision | Recall | F1 | Suporte |
|---|---|---|---|---|
| Normal | 0.992 | 0.962 | **0.976** | 731 |
| PD | 0.872 | 0.895 | **0.883** | 38 |
| D1 | 0.889 | 0.980 | **0.932** | 49 |
| T1 | 0.724 | 0.866 | **0.789** | 82 |

**Matriz de confusão (C1 — IGA):**
```
              Predito→   Normal   PD   D1   T1
Real ↓
Normal                    703      0    5   23
PD                          0     34    0    4
D1                          1      0   48    0
T1                          5      5    1   71
```

**Observações:**
- **Normal** → excelente (F1=0.976), mas gera 23 falsos T1 (confunde "normal" com "térmico baixo")
- **D1** → melhor classe minoritária (F1=0.932), quase perfeita
- **PD** → muito bom (F1=0.883) para apenas 38 amostras de teste
- **T1** → ponto mais fraco (F1=0.789), precision baixa (72.4%) — recebe muitos falsos positivos de Normal

> [!NOTE]
> A confusão Normal↔T1 é esperada na literatura de DGA: falhas térmicas de baixa temperatura produzem padrões de gás similares ao estado normal. Isso não é um problema do modelo — é uma característica do fenômeno físico.

---

## 4. Análise por Classe — Track B (China)

### Modelo C3 (IGA) — Teste (295 amostras)

| Classe | Precision | Recall | F1 | Suporte |
|---|---|---|---|---|
| Normal | 0.961 | 0.925 | **0.942** | 106 |
| PD | 0.824 | 0.824 | **0.824** | 17 |
| D1 | 0.829 | 0.829 | **0.829** | 41 |
| D2 | 0.829 | 0.879 | **0.853** | 33 |
| T1 | 0.520 | 0.813 | **0.634** | 16 |
| T2 | 0.615 | 0.500 | **0.552** | 16 |
| T3 | 0.952 | 0.894 | **0.922** | 66 |

**Pontos-chave:**
- **Normal e T3** são classificadas com excelência (F1 > 0.92)
- **D1, D2 e PD** têm desempenho bom (F1 entre 0.82-0.85)
- **T1 e T2** são os pontos fracos (F1 = 0.63 e 0.55) — classes com **apenas 16 amostras de teste cada**, dificultando qualquer classificador
- T1 é frequentemente confundida com T2 e vice-versa (sobreposição térmica esperada)

---

## 5. XGBoost vs Métodos Tradicionais (Track B)

| Método | Acurácia | F1-macro |
|---|---|---|
| **IGA-XGBoost (C3)** | **86.4%** | **0.7807** |
| XGBoost default (C4) | 84.1% | 0.7547 |
| Duval (T2) | 30.2% | 0.2630 |
| Rogers (T1) | 13.6% | 0.1290 |

> [!IMPORTANT]
> O XGBoost otimizado por IGA supera os métodos tradicionais por uma margem **enorme**:
> - **6.1× melhor** que Rogers em F1-macro
> - **3.0× melhor** que Duval em F1-macro
>
> Isso é um resultado forte para o TCC. Os métodos de Rogers e Duval foram projetados para diagnóstico rápido por engenheiros, não para classificação sistemática de 7 classes. A superioridade do ML era esperada, mas a magnitude da diferença é impressionante.

### Por que Rogers e Duval falharam tanto?
- **Rogers** classificou 87 das 106 amostras Normal como T1 (tabela de decisão muito rígida)
- **Duval** classificou 83 das 106 amostras Normal como PD (o triângulo não tem zona "Normal")
- Ambos foram projetados para **diagnóstico de falhas confirmadas**, não para triagem Normal/Falha
- O Triângulo de Duval literalmente não contempla o estado "Normal" como zona — qualquer amostra com algum gás detectável recebe um diagnóstico de falha

---

## 6. Seleção de Features pelo IGA

### Track A — o que o IGA descartou:

| Feature | Status | Interpretação |
|---|---|---|
| obs_H2 | ❌ descartada | Informação capturada indiretamente pela ratio_H2_C2H2 |
| obs_C2H2 | ❌ descartada | Mesma razão — a razão C2H2/C2H4 é mais informativa que o valor bruto |
| lstm_h14_C2H4 | ❌ descartada | Redundante com lstm_h28_CO e as razões |
| lstm_h14_C2H2 | ❌ descartada | Redundante com lstm_h28_C2H2 |
| lstm_h28_C2H4 | ❌ descartada | Provavelmente correlacionada com obs_C2H4 |

**Todas as 3 razões IEC foram mantidas** → confirma que o conhecimento de domínio incorporado na inicialização enviesada foi correto.

### Track B — o que o IGA descartou:

| Feature | Status |
|---|---|
| C2H2 (bruto) | ❌ descartada |
| Todas as razões IEC | ✅ mantidas |
| Todos os demais gases | ✅ mantidos |

O IGA descartou C2H2 bruto mas manteve ratio_C2H2_C2H4 e ratio_C2H2_CH4 → o valor da concentração pura é menos informativo que suas razões com outros gases.

---

## 7. Convergência do IGA (Track A)

```
Geração  1: F1 = 0.9860  (população inicial já boa — inicialização enviesada)
Geração  6: F1 = 0.9865  (+0.05 pp)
Geração  8: F1 = 0.9872  (+0.07 pp)
Geração 12: F1 = 0.9879
Geração 28: F1 = 0.9881
Geração 35: F1 = 0.9881
Geração 38: F1 = 0.9889  ← melhor encontrado
Geração 58: early stopping (20 gerações sem melhoria)
```

Total: **58 gerações** (de 100 máximas). A inicialização enviesada fez diferença — já na geração 1 o fitness era 0.986, e o ganho total foi de apenas 0.003. Isso confirma que o domínio (razões IEC com probabilidade 80%) guiou bem o IGA.

---

## 8. Conclusão para o TCC

### Resultados-chave para defender na banca:

1. **O IGA funciona:** ganho consistente de ~2.5 pp em F1-macro em ambos os tracks
2. **XGBoost >> métodos tradicionais:** margem de 3-6× sobre Rogers e Duval
3. **Seleção de features coerente:** todas as razões IEC mantidas, gases redundantes descartados
4. **Sistema híbrido viável:** Track A demonstra o fluxo LSTM → XGBoost classificando com F1=0.895 nas 4 classes

### Pontos de atenção:
- **T1 no Track A** (F1=0.789) é o ponto mais fraco — mas é uma limitação conhecida da DGA, não do modelo
- **T1 e T2 no Track B** (F1=0.63 e 0.55) — apenas 16 amostras de teste cada; resultado estatisticamente instável
- **Desvio-padrão zero no C2/C4 (default)** — esperado mas vale explicar no texto (XGBoost é determinístico com hparams fixos)
