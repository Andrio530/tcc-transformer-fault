# Protocolo de Validação Experimental

Este documento estabelece o protocolo de validação metodológica a ser seguido em todos os experimentos do Trabalho de Conclusão de Curso (TCC II). O objetivo é garantir a robustez, confiabilidade e reprodutibilidade dos resultados obtidos pelos modelos de Machine Learning (LSTM e XGBoost).

A validação de modelos preditivos e de classificação exige a triangulação de múltiplas métricas e a ausência estrita de vazamento de dados. 

---

## Critérios de Validação

### 1. Separação Estrita de Dados (Data Leakage)
- [ ] O conjunto de teste nunca deve ser utilizado para treinamento, seleção de arquitetura ou otimização de hiperparâmetros.
- [ ] O modelo LSTM deve ser avaliado exclusivamente no *split* de teste oficial da base Katser (900 séries).
- [ ] O modelo XGBoost deve ser avaliado exclusivamente no *split* de teste reservado (15% da base de classificação, conforme delineado na metodologia do trabalho).
- [ ] Verificação de duplicatas e intersecção entre conjuntos de treino e teste concluída estritamente antes da fase de modelagem.

### 2. Reprodutibilidade e Avaliação Estatística
- [ ] Os resultados reportados (Acurácia, F1-Score, MAE, R², etc.) devem ser apresentados como média ± desvio padrão de múltiplas execuções independentes (com diferentes *seeds* de inicialização).
- [ ] A variância inter-execuções deve ser reportada e analisada; uma variância excessiva indica instabilidade do modelo e exige discussão metodológica.

### 3. Comparação com Baselines do Estado da Arte
- [ ] Os resultados propostos devem ser comparados contra baselines consolidados do setor elétrico:
  - Triângulo de Duval.
  - Método de Rogers.
- [ ] Os resultados devem ser comparados com baselines algorítmicos e literatura recente:
  - XGBoost padrão (sem o Algoritmo Genético Melhorado - IGA).
  - XGBoost + IGA (sem os atributos temporais derivados da LSTM).
  - Modelos de referência propostos por autores como Wu et al. (2021).

### 4. Análise Granular de Erros
- [ ] Métricas agregadas (Acurácia Global / F1-Macro) devem ser invariavelmente acompanhadas pela Matriz de Confusão para detecção de vieses minoritários.
- [ ] Erros de predição devem ser analisados quanto à sua plausibilidade termodinâmica e física (ex: confusão entre falhas de baixa e média temperatura T2↔T3 versus erros estatisticamente implausíveis como Descargas Parciais PD↔T3).

### 5. Interpretabilidade Global e Local (Método SHAP)
- [ ] Os atributos (*features*) selecionados como mais determinantes pelo método SHAP devem possuir coerência com os princípios físicos da engenharia de alta tensão (ex: importância das proporções IEC 60599).
- [ ] Atributos destituídos de justificativa termoquímica que apresentem alta importância devem ser tratados metodologicamente como potenciais indícios de vazamento de informação (*data leakage* indireto).

---

## Histórico de Validações e Entregáveis

| Data | Componente / Fase | Status da Validação | Observações |
|---|---|---|---|
| Ago/2026 | Base de Classificação (DGA) | Concluído (Critério 1) | 349 duplicatas removidas no escopo global; processo documentado em `data/README.md`. |
| Ago/2026 | Base de Previsão Temporal (Katser) | Concluído (Critério 1) | Zero duplicatas exatas entre treino e teste; filtragem de instâncias redundantes registrada em `katser_validation_report.json`. |
| Set/2026 | Avaliação LSTM (Fase 3) | Concluído (Critérios 1, 2) | R² > 0.999 em escala original (ppm). Validação estruturada a partir da média de 5 *seeds* distintas. Escalador ajustado estritamente no conjunto de treinamento. |

