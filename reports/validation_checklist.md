# Checklist de Validação de Resultados

Este documento existe para responder a uma pergunta que não tem resposta
automática: **"como eu sei que o resultado da saída está correto?"**

Em Machine Learning não existe prova de correção — existe acúmulo de
evidências independentes. Se todas apontam na mesma direção, há confiança
razoável. Se uma destoa, é sinal de alerta que precisa ser investigado
antes de aceitar qualquer número como resultado final.

**Use este checklist toda vez que um modelo (LSTM ou XGBoost) produzir um
resultado que você pretende reportar no texto do TCC II.** Não é uma
etapa de "final de projeto" — se aplica a cada rodada de experimento.

---

## Checklist de 8 pontos

### 1. Testei em dado nunca visto pelo modelo?
- [ ] LSTM avaliada apenas no split de teste oficial do Katser (900 séries)
- [ ] XGBoost avaliado apenas no split de teste reservado (15%, Seção 3.9),
      nunca usado para ajuste de hiperparâmetro ou seleção de modelo

### 2. Rodei múltiplas sementes e reportei média ± desvio padrão?
- [ ] Nunca reportar um único número solto de acurácia/F1/MAE
- [ ] Reportar sempre média e desvio padrão sobre múltiplas execuções
      (Seção 3.9 já prevê isso)
- [ ] Desvio padrão alto = modelo não confiável, mesmo com boa média —
      isso deve ser discutido no texto, não escondido

### 3. Comparei contra os baselines obrigatórios?
- [ ] Duval / Rogers (baseline tradicional)
- [ ] XGBoost puro sem IGA
- [ ] XGBoost+IGA sem atributos temporais da LSTM
- [ ] Reprodução do Wu et al. (2021)
- [ ] Meu modelo supera os baselines de forma consistente (não só na média,
      também considerando a variância entre execuções)?

### 4. Olhei a matriz de confusão, não só a métrica agregada?
- [ ] F1-macro/acurácia sozinhos escondem desbalanceamento — sempre
      complementar com a matriz de confusão
- [ ] Identifiquei quais pares de classe concentram os erros

### 5. Os erros fazem sentido fisicamente?
- [ ] Erros entre classes vizinhas (ex: T2↔T3) são mais aceitáveis
- [ ] Erros entre classes fisicamente distantes (ex: PD↔T3) são bandeira
      vermelha — sugerem que o modelo não aprendeu a física do problema

### 6. Rodei SHAP — os atributos mais importantes fazem sentido?
- [ ] As razões IEC 60599 e concentrações fisicamente relevantes para cada
      classe aparecem como mais importantes?
- [ ] Nenhum atributo "suspeito" (ex: relacionado a ID ou ordem de coleta)
      aparece como dominante — isso indicaria vazamento de informação

### 7. O resultado está na faixa plausível da literatura?
- [ ] Nem catastroficamente pior que Wu et al. (~99%) sem explicação
- [ ] Nem "perfeito demais" (>99,5%, ou zero erro) sem investigar —
      resultado bom demais é sinal de vazamento de dado, não de sucesso

### 8. Verifiquei vazamento de dado?
- [ ] Duplicatas entre treino e teste (rodar deduplicação antes do split)
- [ ] Mesmo transformador/série aparecendo em treino e teste
- [ ] Nenhum atributo do vetor de entrada "entrega" a resposta de forma
      indireta (ex: um atributo derivado que já embute a classe)

---

## Registro de execução

Preencher esta seção conforme cada checagem for feita ao longo do TCC II,
com data e observações — isso vira evidência direta para a banca de que a
validação foi feita de forma sistemática, não ad hoc.

| Data | Módulo | Checklist completo? | Observações |
|---|---|---|---|
| 2026-08 | Base de dados (classificação) | Parcial (itens 8 aplicado à base bruta) | 349 duplicatas encontradas e documentadas em data/README.md |
| 2026-08 | Base de dados (LSTM/Katser) | Parcial (itens 1, 8 aplicados à base bruta) | 0 vazamento treino/teste, 0 duplicatas exatas, 57/8265 quase-duplicatas — ver reports/metrics/katser_validation_report.json |
| 2026-09 | LSTM com normalização per-gas | Sim (itens 1, 2, 5, 7, 8) | R² > 0.999 todos os gases, CV=5.8%, C2H2 corrigido (−0.34 → 0.9996). Métricas em espaço normalizado [0,1]. Scaler fitado exclusivamente no treino. |
