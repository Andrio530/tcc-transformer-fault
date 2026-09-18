# PROMPT DE CONTINUIDADE — TCC II: Predição Dinâmica de Falhas em Transformadores

Cole este documento inteiro como primeira mensagem/contexto para a IA que
vai continuar o projeto. Ele contém tudo que já foi decidido e por quê —
não repita investigação de dados nem questione as decisões abaixo sem
motivo novo. O objetivo agora é IMPLEMENTAR, a partir da Fase 2.

---

## 1. Contexto do projeto

TCC II de Ândrio Gabriel Epping (Engenharia da Computação, UNISINOS).
Modelo híbrido de dois estágios para predição proativa de falhas
incipientes em transformadores de potência via Análise de Gases
Dissolvidos (DGA):

- **Estágio 1 (LSTM)**: prevê concentração futura de gases dissolvidos a
  partir de séries temporais históricas (regressão multivariada).
- **Estágio 2 (IGA-XGBoost)**: classifica o tipo de falha (Normal, PD, D1,
  D2, T1, T2, T3) usando atributos observados + atributos derivados da
  previsão do Estágio 1, com seleção de atributos e otimização de
  hiperparâmetros via Algoritmo Genético Melhorado (IGA).

O repositório já está estruturado (Fase 0) e as duas bases de dados já
foram localizadas, baixadas e validadas (Fase 1). **Não repita a busca de
dados — leia a Seção 3 abaixo primeiro.**

## 2. Estrutura do repositório (já existe, respeitar)

```
data/
  external/
    dga_compiled_zh/           # base de CLASSIFICAÇÃO (Estágio 2)
      dataset_2321_7classes.xlsx
    katser_npp_transformers/    # base de PREVISÃO TEMPORAL (Estágio 1)
      data_train/ (2100 arquivos .csv)
      data_test/ (900 arquivos .csv)
      labels_fdd_train.csv, labels_fdd_test.csv
      labels_rul_train.csv, labels_rul_test.csv
    mendeley_98f4z3f8tx/         # base DESCARTADA — não usar, mantida só p/ histórico
  raw/
  processed/                    # saídas do pipeline devem ir aqui
src/
  config.py                     # SEED=42, caminhos, constantes de domínio — importar sempre daqui
  preprocessing/
    validate_katser_data.py     # já criado e executado — reexecutar se a base mudar
  lstm/                         # vazio — Fase 3
  iga_xgboost/                  # vazio — Fase 5
  evaluation/                   # vazio — Fase 7
reports/
  validation_checklist.md       # checklist de 8 pontos — aplicar a TODO resultado reportado
  resumo_reuniao_orientadora.md # decisões pendentes de aval formal (ver Seção 5)
  metrics/katser_validation_report.json  # relatório de validação já gerado
data/README.md                  # detalhamento técnico completo de proveniência dos dados
```

## 3. Decisões de dado já tomadas (NÃO reabrir sem motivo novo)

### 3.1 Base de classificação (Estágio 2)
- Adotada: dataset compilado publicamente (GitHub `alan-456/transformer-fault-dataset`),
  2.321 amostras, 7 classes completas (Normal, PD, D1, D2, T1, T2, T3).
- Substituiu a base "Wu et al. 2021 / 430 amostras" citada no TCC I, que
  foi investigada e confirmada como **não correspondente à realidade**
  (fonte real é Kirkbas et al. 2020: 150 amostras, 6 classes, proprietária,
  sem download público).
- **Qualidade conhecida**: 0 nulos, 0 negativos, **349 duplicatas exatas
  (15%) — DEDUPLICAR OBRIGATORIAMENTE antes de qualquer split treino/teste**.
  Cauda longa extrema nos gases (H2: 0–92.600 ppm) — avaliar log-transform
  antes do min-max da Seção 3.4 do TCC.

### 3.2 Base de previsão temporal (Estágio 1)
- Adotada: **Katser et al. (2022)**, arXiv 2211.11013, Skoltech/Rosatom —
  dado real declarado explicitamente pelos autores ("real-world data").
  3.000 séries (2.100 treino + 900 teste, split oficial dos autores), 420
  pontos por série, amostrados a cada 12h (~210 dias por série).
- Substituiu a base "Wang, Littler e Liu 2023" citada no TCC I, que foi
  confirmada como indisponível publicamente (dado proprietário/GE).
- **A simulação Monte Carlo prevista na Seção 3.11 do TCC I como
  contingência FOI ABANDONADA — não está em uso em nenhuma parte do
  projeto.** Não a reintroduza a menos que a base Katser se mostre
  inviável durante a implementação (o que não é esperado).
- **Validação já executada**: 0 vazamento treino/teste, 0 duplicatas
  exatas, 0,7% de quase-duplicatas (aceitável). Ver
  `reports/metrics/katser_validation_report.json` para o relatório
  completo.

### 3.3 Limitação estrutural importante — 4 gases, não 7
A base Katser só tem **4 gases**: H2, CO, C2H4, C2H2 (não os 7 da Seção
3.5.1 do TCC I, que incluía CH4, C2H6, CO2).

**Decisão de trabalho adotada** (pendente confirmação formal da
orientadora, mas já é o padrão a seguir na implementação):
- A LSTM prevê apenas os 4 gases disponíveis.
- Na Engenharia de Atributos (Seção 3.6 do TCC), o Grupo 3 (atributos
  temporais/previstos) cobre só esses 4 gases.
- Os outros 3 gases (CH4, C2H6, CO2) — presentes na base de classificação —
  entram no vetor de atributos apenas como Grupo 1 (valor observado), sem
  contraparte de previsão temporal no Grupo 3.

## 4. Fases já concluídas vs. pendentes

- [x] Fase 0 — Setup do repositório
- [x] Fase 1 — Bases de dados obtidas e validadas (ver Seção 3 acima)
- [ ] **Fase 2 — Pipeline de pré-processamento** ← COMEÇAR AQUI
  - [x] Deduplicar base de classificação (349 duplicatas)
  - [x] Decidir e aplicar normalização (testar log-transform antes do min-max)
  - [x] Construir janelas deslizantes na base Katser (tamanho `w` a definir
        experimentalmente, conforme Seção 3.5.1 do TCC — testar valores
        diferentes e comparar impacto no MAE/RMSE do Estágio 1)
  - [x] Split treino/validação (o teste da LSTM já vem oficial do Katser,
        900 séries — só falta separar uma fatia de validação dentro das
        2.100 de treino, respeitando ordem cronológica)
  - [x] SMOTE na base de classificação (Seção 3.4 do TCC — aplicar só no
        treino, por dobra, nunca no teste)
- [ ] Fase 3 — Módulo LSTM (Seção 3.5 do TCC): arquitetura empilhada de 2
      camadas, Adam, early stopping, avaliar via MAE/RMSE por gás e
      agregado, na base de teste oficial do Katser (900 séries)
- [ ] Fase 4 — Engenharia de atributos (Seção 3.6): Grupo 1 (observados, 7
      gases da base de classificação), Grupo 2 (razões IEC 60599), Grupo 3
      (previsões da LSTM, só 4 gases — ver Seção 3.3 acima)
- [ ] Fase 5 — IGA + XGBoost (Seções 3.7–3.8): cromossomo binário+contínuo
      via DEAP, F1-macro walk-forward como fitness, população 50, até 100
      gerações
- [ ] Fase 6 — Protocolo de ablação (Seção 3.9): comparar contra Duval,
      Rogers, XGBoost puro, XGBoost+IGA sem atributos temporais, e
      reprodução do Wu et al. (2021)
- [ ] Fase 7 — Avaliação final + SHAP (Seção 3.9 + interpretabilidade)
- [ ] Fase 8 — Escrita do Capítulo 4 / TCC II

## 5. Pendência formal — não é bloqueante para começar a codar

Existe um documento (`reports/resumo_reuniao_orientadora.md`) com 4 pontos
que precisam do aval formal da orientadora (Profa. Janaína) em algum
momento próximo: a troca de base de classificação, a adoção do Katser, a
redução de 7→4 gases na LSTM, e uma anomalia estatística observada na
classe "Normal" do Katser (variação de CO maior que nas classes de falha —
documentada, não necessariamente um problema, mas vale registrar no
texto). **Isso não impede começar a Fase 2** — o código pode e deve
avançar em paralelo.

## 6. Regra de ouro para todo resultado reportado

Antes de aceitar qualquer métrica (MAE, RMSE, F1, acurácia, AUC-ROC) como
válida para entrar no texto do TCC, aplicar o checklist completo de
`reports/validation_checklist.md` (8 pontos: dado de teste nunca visto,
múltiplas seeds com média±desvio, comparação contra baselines, matriz de
confusão além da métrica agregada, plausibilidade física dos erros, SHAP
para checar se o modelo aprendeu pelo motivo certo, plausibilidade externa
vs. literatura, checagem de vazamento). Resultado "bom demais" (ex: >99,5%
sem explicação) é motivo de suspeita de vazamento, não de comemoração.

## 7. Convenções técnicas a seguir

- Seed fixa `RANDOM_SEED = 42` em `src/config.py` — importar de lá, nunca
  hardcode local.
- Todo código novo vai em `src/<módulo>/`, não em notebooks soltos —
  notebooks são só para exploração pontual.
- Saídas de dados processados vão em `data/processed/`, nunca sobrescrever
  `data/raw/` ou `data/external/`.
- Métricas de cada experimento salvas em `reports/metrics/`, figuras em
  `reports/figures/`.
- `requirements.txt` já tem as versões fixadas (TensorFlow 2.16.1, XGBoost
  2.0.3, scikit-learn 1.4.2, imbalanced-learn 0.12.3, DEAP 1.4.1, SHAP
  0.45.0) — seguir essas versões por reprodutibilidade (Seção 3.10 do TCC).

## 8. O que fazer agora

Comece pela Fase 2 (pré-processamento), na ordem listada na Seção 4.
Antes de escrever qualquer código, leia `data/README.md` na íntegra para
o detalhamento técnico completo de cada base, e `src/config.py` para as
constantes já definidas (não redefinir gases, classes, razões IEC 60599
etc. em outro lugar).
