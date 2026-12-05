# Diagnóstico Dinâmico de Falhas em Transformadores

Trabalho de Conclusão de Curso (TCC) da Unisinos

- **Autor** Ândrio Gabriel Epping
- **Orientadora** Profa. Me. Janaína Conceição Sutil Lemos

O projeto investiga o diagnóstico de falhas em transformadores de potência por meio da Análise de Gases Dissolvidos (DGA). Um algoritmo genético imune (IGA) otimiza o classificador XGBoost. Na base temporal, o classificador combina medições observadas, razões entre gases e estimativas de concentração produzidas pela LSTM. Na base de amostras estáticas, usa as concentrações medidas e as razões entre gases.

## Bases de dados

- A **base de Katser et al. (2022, arXiv 2211.11013)** reúne 3.000 séries temporais, com medições a cada 12 horas de H₂, CO, C₂H₄ e C₂H₂. O diagnóstico cobre quatro classes (Normal, PD, D1 e T1). A avaliação final usa as 900 séries de teste da base original. [Base temporal](data/external/katser_npp_transformers/)
- A **compilação de DGA**, obtida do repositório `alan-456/transformer-fault-dataset`, reúne 2.321 amostras antes da deduplicação e cobre sete classes (Normal, PD, D1, D2, T1, T2 e T3). [Planilha de sete classes](data/external/dga_compiled_zh/dataset_2321_7classes.xlsx)

O pré-processamento separa os conjuntos de treino, validação e teste. O teste fica reservado para a avaliação final, e os parâmetros de normalização são ajustados com os dados de treino.

## Estrutura

- `data/external/` contém as bases originais.
- `data/processed/` contém os conjuntos processados, os modelos treinados e os parâmetros de normalização.
- `src/` contém o pré-processamento, a engenharia de atributos, o treinamento e a avaliação.
- `reports/` contém as métricas e figuras dos experimentos.

## Instalação e execução

Na raiz do repositório, crie e ative um ambiente virtual com Python 3.11.

- No PowerShell, execute `py -3.11 -m venv .venv` e depois `.\.venv\Scripts\Activate.ps1`.
- No Linux e no macOS, execute `python3.11 -m venv .venv` e depois `source .venv/bin/activate`.

Instale as dependências e execute as etapas na ordem do projeto.

```sh
python -m pip install -r requirements.txt
python -m src.preprocessing.run_preprocessing
python -m src.lstm.run_lstm --normalizar
python -m src.feature_engineering.run_feature_engineering
python -m src.iga_xgboost.run_iga_xgboost
```

A avaliação da LSTM em múltiplos horizontes é opcional.

```sh
python -m src.lstm.multi_horizon_eval --normalizar
```
