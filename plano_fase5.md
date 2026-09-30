# Plano de Implementação — Fase 5: IGA-XGBoost

## Visão Geral

A Fase 5 implementa o **Estágio 2** da arquitetura híbrida: um classificador XGBoost otimizado por IGA (Improved Genetic Algorithm) que recebe as features produzidas na Fase 4 e classifica o tipo de falha do transformador.

O IGA faz duas coisas **simultaneamente** num único processo evolutivo:
1. **Seleciona quais features usar** (nem todas as 15 ou 9 features podem ser úteis).
2. **Otimiza os hiperparâmetros do XGBoost** (learning_rate, max_depth, n_estimators, etc.).

---

## Dados de Entrada (gerados na Fase 4)

| | Track A (Katser) | Track B (China) |
|---|---|---|
| Treino | `katser_features_train.csv` (1785 × 16) | `china_features_train_smote.csv` (3458 × 10) |
| Validação | `katser_features_val.csv` (315 × 16) | `china_features_val.csv` (295 × 10) |
| Teste | `katser_features_test.csv` (900 × 16) | `china_features_test.csv` (295 × 10) |
| Features | 15 (Grupos 1+2+3) | 9 (Grupos 1+2) |
| Classes | 4 (Normal, PD, D1, T1) | 7 (Normal, PD, D1, D2, T1, T2, T3) |
| Desbalanceamento | **Sim** — Normal: 81%, PD: 4% | **Não** — SMOTE balanceou (494 cada) |

> [!IMPORTANT]
> **Problema de desbalanceamento no Track A:** O Katser é fortemente desbalanceado (Normal domina com 81%). Precisamos tratar isso. Duas abordagens possíveis:
> - **Opção 1:** Aplicar SMOTE no treino do Katser (como foi feito na China) — requer um passo adicional.
> - **Opção 2:** Usar `scale_pos_weight` e `sample_weight` nativos do XGBoost — sem dado sintético.
> - **Recomendação:** Usar ambos como ablação (um experimento com SMOTE, outro sem) para mostrar o impacto.

---

## Arquitetura do Cromossomo IGA

O cromossomo do IGA é **híbrido** — parte binária (seleção de features) e parte contínua (hiperparâmetros):

```
Cromossomo = [b₁, b₂, ..., bₙ, lr, max_depth, n_est, subsample, colsample, gamma, min_cw, reg_alpha, reg_lambda]
              ←── binário ──→  ←──────────────── contínuo (hiperparâmetros) ──────────────────────────────→
```

### Parte Binária (seleção de features)
| Bit | Feature (Track A) | Feature (Track B) |
|---|---|---|
| b₁ | obs_H2 | H2 |
| b₂ | obs_CO | CH4 |
| b₃ | obs_C2H4 | C2H6 |
| b₄ | obs_C2H2 | C2H4 |
| b₅ | ratio_C2H2_C2H4 | C2H2 |
| b₆ | ratio_H2_C2H2 | ratio_CH4_H2 |
| b₇ | ratio_CO_C2H4 | ratio_C2H2_C2H4 |
| b₈ | lstm_h14_H2 | ratio_C2H4_C2H6 |
| b₉ | lstm_h14_CO | ratio_C2H2_CH4 |
| b₁₀ | lstm_h14_C2H4 | — |
| b₁₁ | lstm_h14_C2H2 | — |
| b₁₂ | lstm_h28_H2 | — |
| b₁₃ | lstm_h28_CO | — |
| b₁₄ | lstm_h28_C2H4 | — |
| b₁₅ | lstm_h28_C2H2 | — |

**1 = feature selecionada, 0 = feature descartada.**

Restrição: ao menos 2 features devem estar ativas (cromossomo com <2 bits ativos recebe fitness = 0).

### Parte Contínua (hiperparâmetros XGBoost)

| Parâmetro | Faixa | Tipo | Descrição |
|---|---|---|---|
| learning_rate | [0.01, 0.3] | float | Taxa de aprendizado |
| max_depth | [3, 12] | int | Profundidade máxima da árvore |
| n_estimators | [50, 500] | int | Número de árvores |
| subsample | [0.5, 1.0] | float | Fração de amostras por árvore |
| colsample_bytree | [0.3, 1.0] | float | Fração de features por árvore |
| gamma | [0, 5] | float | Regularização de poda |
| min_child_weight | [1, 10] | int | Peso mínimo por folha |
| reg_alpha | [0, 1] | float | Regularização L1 |
| reg_lambda | [0, 5] | float | Regularização L2 |

---

## Fitness Function

```python
def fitness(cromossomo):
    features_selecionadas = extrair_features(cromossomo)
    hiperparametros = extrair_hiperparametros(cromossomo)
    
    if len(features_selecionadas) < 2:
        return 0.0
    
    modelo = XGBClassifier(**hiperparametros)
    
    # Stratified K-Fold no treino (k=5)
    scores = cross_val_score(modelo, X_train[features_selecionadas], y_train,
                             cv=StratifiedKFold(5), scoring='f1_macro')
    
    return scores.mean()
```

**F1-macro** é a métrica de fitness porque:
- Trata todas as classes igualmente (importante com desbalanceamento).
- É a métrica padrão em classificação multi-classe na literatura de DGA.

---

## Operadores Genéticos

| Operador | Estratégia | Detalhes |
|---|---|---|
| **Seleção** | Torneio (k=3) | Seleciona o melhor de 3 indivíduos aleatórios |
| **Crossover** | Uniforme (bits) + BLX-α (contínuo) | α = 0.5 para explorar entre os pais |
| **Mutação** | Bit-flip (p=0.1/bit) + Gaussiana (σ=0.1) | Mutação adaptativa por gene |
| **Elitismo** | Top 2 indivíduos passam direto | Garante que o melhor nunca piora |
| **Early stop** | 20 gerações sem melhoria | Parâmetro IGA_GERACOES_SEM_MELHORIA no config.py |

### "Improved" do IGA: o que torna ele melhorado?
- **Inicialização enviesada:** razões IEC têm 80% de chance de começar ativas (IGA_PROB_ATIVACAO_RAZOES_IEC = 0.8), guiando o algoritmo com conhecimento de domínio.
- **Elitismo:** os 2 melhores nunca são substituídos.
- **Early stopping:** converge mais rápido em prática.

---

## Módulos a Implementar

### Módulo 1: `src/iga_xgboost/iga.py` — O Motor Genético

Classe `IGA` com a lógica genérica do algoritmo:
- `inicializar_populacao()` — cria N cromossomos com inicialização enviesada
- `avaliar_populacao()` — calcula fitness de cada cromossomo
- `selecionar()` — torneio k=3
- `cruzar()` — crossover uniforme + BLX-α
- `mutar()` — bit-flip + gaussiana
- `evoluir()` — loop principal com early stopping
- `melhor_individuo()` — retorna o cromossomo com maior fitness

### Módulo 2: `src/iga_xgboost/cromossomo.py` — Codificação/Decodificação

Funções para:
- Codificar/decodificar cromossomo ↔ (features, hiperparâmetros)
- Validar cromossomo (mín. 2 features)
- Gerar cromossomo aleatório com inicialização enviesada

### Módulo 3: `src/iga_xgboost/train_hybrid.py` — Track A (Katser)

Pipeline completo:
1. Carrega `katser_features_{train,val,test}.csv`
2. Aplica SMOTE no treino (tratamento de desbalanceamento)
3. Executa IGA → obtém melhor (features, hiperparâmetros)
4. Treina XGBoost final com os melhores parâmetros
5. Avalia no teste → salva métricas

### Módulo 4: `src/iga_xgboost/train_classification.py` — Track B (China)

Pipeline análogo ao Track A, mas com:
- 9 features (sem Grupo 3)
- 7 classes
- Treino SMOTE já aplicado na Fase 2

### Módulo 5: `src/iga_xgboost/run_iga_xgboost.py` — Ponto de entrada

Script unificado que executa Track A, Track B e ablações.

---

## Protocolo de Ablação (Track A)

Estes experimentos provam o valor da LSTM para a banca:

| ID | Features usadas | O que testa |
|---|---|---|
| A1 | Grupos 1+2+3 (todos) | Performance máxima do sistema híbrido |
| A2 | Grupos 1+2 (sem LSTM) | O Grupo 3 realmente melhora a classificação? |
| A3 | Grupo 3 apenas (só LSTM) | As previsões LSTM sozinhas conseguem classificar? |
| A4 | Grupos 1+2+3, XGBoost default (sem IGA) | O IGA realmente melhora vs. XGBoost padrão? |

A diferença A1 vs. A2 é o resultado mais importante do TCC — se A1 > A2, o argumento "a LSTM contribui para a classificação" está provado.

---

## Saídas Esperadas

```
reports/
├── metrics/
│   ├── iga_track_a_results.json     ← métricas Track A (4 classes)
│   ├── iga_track_b_results.json     ← métricas Track B (7 classes)
│   ├── iga_ablation_results.json    ← comparação A1/A2/A3/A4
│   └── iga_evolution_log.json       ← histórico de fitness por geração
├── figures/
│   ├── confusion_matrix_track_a.png
│   ├── confusion_matrix_track_b.png
│   ├── iga_convergence.png          ← curva de fitness por geração
│   └── shap_feature_importance.png  ← importância das features (SHAP)
data/processed/
├── iga_best_model_track_a.pkl       ← modelo final salvo
└── iga_best_model_track_b.pkl
```

---

## Parâmetros de Config (já definidos em `src/config.py`)

| Parâmetro | Valor | Uso |
|---|---|---|
| `IGA_POPULACAO` | 50 | Tamanho da população |
| `IGA_MAX_GERACOES` | 100 | Máximo de gerações |
| `IGA_GERACOES_SEM_MELHORIA` | 20 | Early stopping |
| `IGA_PROB_ATIVACAO_RAZOES_IEC` | 0.8 | Inicialização enviesada para razões |
| `IGA_PROB_ATIVACAO_DEMAIS` | 0.5 | Inicialização para demais features |
| `RANDOM_SEED` | 42 | Reprodutibilidade |
| `SEEDS_AVALIACAO` | [42, 123, 456, 789, 2024] | 5 runs para média ± desvio |

---

## Ordem de Implementação

1. `cromossomo.py` — codificação sem dependência externa
2. `iga.py` — motor genético (depende de cromossomo.py)
3. `train_hybrid.py` — Track A completo (depende de iga.py)
4. `train_classification.py` — Track B (reutiliza iga.py)
5. `run_iga_xgboost.py` — script de execução unificado
6. Avaliação e gráficos (pode ficar na Fase 6/7 ou ser incluído aqui)

---

## Tempo Estimado de Execução

- **IGA com 50 indivíduos × 100 gerações × 5-fold CV:** ~10–30 min por track (CPU local).
- **Ablação (4 experimentos × 5 seeds):** ~1–2 horas total.
- **Recomendação:** rodar localmente (não precisa de GPU — XGBoost é CPU-bound).
