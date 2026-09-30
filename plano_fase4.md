# Plano de Implementação Revisado — Fases 4–7

## Decisão Arquitetural (Set/2026)

Após análise detalhada das limitações de dados disponíveis, o projeto adota **dois caminhos experimentais complementares** que se reforçam mutuamente:

| | Track A — Sistema Híbrido | Track B — Classificador Ampliado |
|---|---|---|
| **Dataset** | Katser et al. (2022) | Base compilada chinesa |
| **Tipo de dado** | Séries temporais reais | Snapshots estáticos (ppm) |
| **Gases** | H2, CO, C2H4, C2H2 | H2, CH4, C2H6, C2H4, C2H2 |
| **Classes** | 4 (Normal, PD, D1, T1) | 7 (Normal, PD, D1, D2, T1, T2, T3) |
| **Grupos de features** | Grupo 1 + Grupo 2 + **Grupo 3 (LSTM)** | Grupo 1 + Grupo 2 |
| **O que demonstra** | A arquitetura híbrida funciona de ponta a ponta com dados reais | O classificador é robusto com mais classes e comparável aos métodos tradicionais |

### Justificativa

As bases públicas de DGA com classificação rotulada não possuem séries temporais associadas, e a base Katser (que possui séries) cobre apenas 4 das 7 classes padrão IEC. Gerar séries temporais sintéticas para conectar os datasets comprometeria a validade metodológica. A solução adotada preserva a integridade dos dados em ambos os caminhos e permite ao sistema demonstrar o diferencial do Grupo 3 (features temporais) no Track A, e a robustez do classificador contra métodos clássicos no Track B.

---

## Estado Atual — O que já foi feito

| Fase | Status | Artefatos |
|---|---|---|
| Fase 0 — Setup | ✅ | Estrutura completa do repositório |
| Fase 1 — Dados | ✅ | Katser (3.000 séries) + China (2.321 amostras), validados |
| Fase 2 — Pré-processamento | ✅ | Deduplicação, normalização, janelas deslizantes, SMOTE |
| Fase 3 — LSTM | ✅ | w*=50, R²>0.999, multi-horizonte avaliado até h=98 (pendente h=112/126 no Colab) |

---

## Fase 4 — Engenharia de Atributos

### 4A. Track A — Features para o sistema híbrido (Katser)

**Arquivo:** `src/feature_engineering/build_katser_features.py` (novo)

#### Etapa 4A.1 — Grupo 1: Valores observados
- Para cada série Katser, extrair os **últimos valores da janela** (posição final da série) como snapshot dos 4 gases: H2, CO, C2H4, C2H2.
- Esses são os valores que o operador "veria" no momento do diagnóstico.

#### Etapa 4A.2 — Grupo 2: Razão IEC calculável
- Com os 4 gases do Katser, **a única razão IEC calculável é `C2H2/C2H4`** (as outras 3 exigem CH4 ou C2H6, ausentes no Katser).
- Essa razão é a mais importante: discrimina descargas elétricas vs. falhas térmicas.
- Razões adicionais calculáveis a partir dos gases Katser (não-IEC mas com respaldo físico):
  - `H2/C2H2` (sensibilidade a descargas parciais)
  - `CO/C2H4` (degradação de celulose vs. pirolise do óleo)

#### Etapa 4A.3 — Grupo 3: Previsões LSTM (o diferencial)
- Para cada série Katser, usar os **últimos w\*=50 pontos reais** como entrada da LSTM treinada.
- Executar previsão recursiva para o(s) horizonte(s) escolhido(s).
- As previsões futuras dos 4 gases se tornam features do Grupo 3.
- **Nenhum dado é sintético.** A janela de entrada é a série temporal real do próprio transformador.

> [!IMPORTANT]
> **Decisão sobre horizontes:** Recomendo usar **h=14** (1 semana) como horizonte primário para as features, pois:
> - É o horizonte mais relevante operacionalmente (previsão de uma semana é acionável).
> - A qualidade preditiva da LSTM ainda é alta nesse ponto (R² > 0.99).
> - Se o IGA for implementado na Fase 5, ele pode selecionar automaticamente entre múltiplos horizontes (h=7, h=14, h=28).

#### Etapa 4A.4 — Montagem do vetor e normalização
- Concatenar: Grupo 1 (4 features) + Grupo 2 (1–3 razões) + Grupo 3 (4 previsões × N horizontes)
- Normalizar com MinMaxScaler fitado apenas no treino
- Labels: usar `labels_fdd` do Katser (4 classes)

**Saídas:**
- `data/processed/katser_xgboost_train.csv`
- `data/processed/katser_xgboost_val.csv`
- `data/processed/katser_xgboost_test.csv`
- `data/processed/katser_feature_scaler.pkl`

---

### 4B. Track B — Features para o classificador ampliado (China)

**Arquivo:** `src/feature_engineering/build_classification_features.py` (novo)

#### Etapa 4B.1 — Grupo 1: Valores observados
- Os 5 gases brutos (H2, CH4, C2H6, C2H4, C2H2) já disponíveis nos CSVs processados.

#### Etapa 4B.2 — Grupo 2: Razões IEC completas
- As 4 razões IEC: `CH4/H2`, `C2H2/C2H4`, `C2H4/C2H6`, `C2H2/CH4`
- Todas calculáveis (a base chinesa tem os 5 gases necessários).
- Tratamento de divisão por zero: `np.where(denom > 0, ratio, 0.0)`

#### Etapa 4B.3 — Normalização
- Aplicar `log1p` + `MinMaxScaler` fitado no treino.
- O Grupo 3 **não é aplicável** neste track (sem séries temporais). Isso é declarado explicitamente como limitação no texto.

**Saídas:**
- `data/processed/china_xgboost_train.csv`
- `data/processed/china_xgboost_val.csv`
- `data/processed/china_xgboost_test.csv`
- `data/processed/china_feature_scaler.pkl`

---

## Fase 5 — IGA + XGBoost

### 5A. Track A — Classificação híbrida (4 classes, com LSTM)

**Arquivo:** `src/iga_xgboost/train_hybrid.py` (novo)

- Input: vetores com Grupos 1+2+3 (features temporais reais)
- Classes: Normal, PD, D1, T1
- IGA: cromossomo binário (seleção de features) + contínuo (hiperparâmetros XGBoost)
- Fitness: F1-macro com cross-validation estratificado
- Resultado esperado: demonstra o ganho do Grupo 3 vs. Grupos 1+2 apenas (ablação)

### 5B. Track B — Classificação ampliada (7 classes, sem LSTM)

**Arquivo:** `src/iga_xgboost/train_classification.py` (novo)

- Input: vetores com Grupos 1+2
- Classes: Normal, PD, D1, D2, T1, T2, T3
- Mesmo framework IGA
- Resultado esperado: supera métodos tradicionais (Duval, Rogers)

---

## Fase 6 — Protocolo de Ablação e Comparação

### Ablações do Track A (mostram valor da LSTM)
| Experimento | Grupos de Features | O que testa |
|---|---|---|
| A1 — Modelo completo | 1 + 2 + 3 | Performance máxima do sistema híbrido |
| A2 — Sem LSTM | 1 + 2 | O Grupo 3 realmente ajuda? |
| A3 — Só LSTM | 3 | As features temporais sozinhas classificam? |
| A4 — XGBoost sem IGA | 1 + 2 + 3 (sem otimização) | O IGA realmente ajuda? |

### Comparações do Track B (mostram valor do ML vs. tradicionais)
| Experimento | Método | Classes |
|---|---|---|
| B1 — XGBoost + IGA | Grupos 1 + 2, otimizado | 7 |
| B2 — XGBoost padrão | Grupos 1 + 2, default | 7 |
| B3 — Triângulo de Duval | Método gráfico clássico | 3–6 |
| B4 — Método de Rogers | Razões de Rogers | 4–6 |

---

## Fase 7 — Avaliação Final + SHAP

- Métricas: Acurácia, F1-macro, F1 por classe, Matriz de Confusão
- Tudo reportado como **média ± desvio padrão** de 5 seeds
- SHAP: importância das features em ambos os tracks
  - Track A: verificar se as features do Grupo 3 (LSTM) são selecionadas como importantes → valida a arquitetura
  - Track B: verificar se as razões IEC aparecem como importantes → valida o conhecimento físico

---

## Resumo Visual

```
┌─────────────────────────────────────────────────────────────────┐
│                    TRACK A — SISTEMA HÍBRIDO                    │
│                                                                 │
│  Katser (3.000 séries, 4 gases, 4 classes)                     │
│       │                                                         │
│       ├── LSTM (Fase 3 ✅) → previsões futuras                 │
│       │                                                         │
│       ├── Grupo 1: snapshot (4 gases)                           │
│       ├── Grupo 2: C2H2/C2H4 + razões derivadas               │
│       └── Grupo 3: previsões LSTM (dados reais!)               │
│               │                                                 │
│               └── IGA-XGBoost → Normal | PD | D1 | T1          │
│                                                                 │
│  ✦ Prova que a arquitetura híbrida funciona                    │
│  ✦ Ablação mostra o ganho do Grupo 3                           │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                TRACK B — CLASSIFICADOR AMPLIADO                 │
│                                                                 │
│  Base chinesa (2.321 amostras, 5 gases, 7 classes)             │
│       │                                                         │
│       ├── Grupo 1: snapshot (5 gases)                           │
│       └── Grupo 2: 4 razões IEC completas                      │
│               │                                                 │
│               └── IGA-XGBoost → 7 classes IEC                  │
│                                                                 │
│  ✦ Mais classes = resultado mais relevante para a indústria    │
│  ✦ Comparação direta com Duval e Rogers                        │
│  ✦ Limitação declarada: sem Grupo 3 (sem séries temporais)     │
└─────────────────────────────────────────────────────────────────┘
```
