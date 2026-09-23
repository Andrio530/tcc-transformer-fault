# Predição Dinâmica de Falhas em Transformadores

Implementação do modelo híbrido LSTM + IGA-XGBoost para predição proativa de
falhas incipientes em transformadores de potência a partir de dados de DGA.

Autor: Ândrio Gabriel Epping — UNISINOS
Orientadora: Profa. Me. Janaína Conceição Sutil Lemos

## Estrutura do repositório

```
data/
  raw/                    # dados originais, nunca editados manualmente
  external/               # datasets de terceiros + README.md com proveniência completa
    dga_compiled_zh/      # dataset de classificação (2.321 amostras, 7 classes) - ver data/README.md
  processed/               # saídas versionadas de cada etapa do pipeline
notebooks/
src/
  config.py                # seed=42, caminhos, constantes de domínio, mapa de rótulos zh->en
  preprocessing/ lstm/ iga_xgboost/ evaluation/
reports/
tests/
```

## IMPORTANTE: leia antes de continuar

1. `reports/resumo_reuniao_orientadora.md` — leve isso para a próxima
   reunião com a Profa. Janaína. Resume todas as decisões de dado tomadas
   e o que precisa do aval dela.
2. `reports/validation_checklist.md` — checklist de 8 pontos para validar
   QUALQUER resultado de modelo antes de aceitá-lo como confiável. Use em
   toda fase daqui pra frente, não só no final.
3. `data/README.md` — detalhamento técnico completo da proveniência de
   cada base de dados.

## Fases de implementação

- [x] Fase 0 — Setup do repositório e ambiente
- [x] Fase 1 — Bases de dados obtidas e validadas
  - [x] Classificação: 2.321 amostras, 7 classes (ver data/README.md)
  - [x] LSTM: 3.000 séries reais (Katser et al., 2022) — ver data/README.md
  - [x] Script de validação de dados criado e executado
        (src/preprocessing/validate_katser_data.py)
  - [x] **Aval da orientadora pendente** — ver reports/resumo_reuniao_orientadora.md
- [x] Fase 2 — Pipeline de pré-processamento
  - [x] Deduplicação da base de classificação (349 duplicatas encontradas)
  - [x] Normalização (avaliar log-transform antes do min-max)
  - [x] Construção de janelas deslizantes (base Katser, 4 gases)
  - [x] Split treino/validação (teste já vem oficial do Katser)
- [x] Fase 3 — Módulo LSTM (previsão temporal, 4 gases)
  - [x] Busca do tamanho da janela ideal (w*=50)
  - [x] Avaliação robusta com 5 seeds aleatórias e normalização per-gas
  - [x] Avaliação de multi-horizontes (degradação da previsão)
- [ ] Fase 4 — Engenharia de atributos (Grupos 1, 2 e 3 — ajustado p/ 4 gases)
- [ ] Fase 5 — IGA + XGBoost (classificação)
- [ ] Fase 6 — Protocolo de ablação
- [ ] Fase 7 — Avaliação final e interpretabilidade (SHAP)
- [ ] Fase 8 — Escrita do Capítulo 4 / TCC II

## Ambiente

```bash
python -m venv .venv
# No Windows (PowerShell):
.\.venv\Scripts\activate
# No Linux/macOS:
# source .venv/bin/activate
pip install -r requirements.txt
```

## Reprodutibilidade

Seed global fixada em `src/config.py` (`RANDOM_SEED = 42`).
