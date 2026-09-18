# Resumo para reunião com a orientadora — decisões da Fase 1

Este documento consolida tudo que foi investigado sobre as bases de dados
do TCC II e lista exatamente o que precisa da validação da Profa. Janaína
antes de seguir para a implementação (Fase 2). Ver `data/README.md` para
o detalhamento técnico completo de cada ponto.

---

## 1. O que mudou em relação ao TCC I

A Seção 3.3 do TCC I descreve a base de classificação como "Wu et al.
(2021), 430 amostras, 7 categorias". Ao investigar a fonte primária,
constatamos que:
- A base real usada por Wu et al. é de **Kirkbas et al. (2020)**: 150
  amostras, 6 categorias, dado proprietário (fornecido pela TEIAS, operadora
  turca), **sem repositório público de download**.
- Portanto, os números "430 / 7 categorias" não correspondem a nenhuma base
  disponível — provavelmente uma confusão de anotação anterior ao TCC II.

**Pedido para a orientadora**: aprovar a correção do texto da Seção 3.3
com a proveniência real (ver ponto 2).

## 2. Bases de dados adotadas (já obtidas e validadas)

### 2.1 Módulo de classificação (Estágio 2 — IGA-XGBoost)
- **Fonte**: dataset compilado publicamente (GitHub, `alan-456/transformer-fault-dataset`),
  reunindo dados de 8 dissertações de universidades chinesas + dataset
  público Enwen Li (2019, IEEE DataPort).
- **Volume**: 2.321 amostras, 7 classes (Normal, PD, D1, D2, T1, T2, T3) —
  taxonomia completa, batendo com o que o TCC I já descrevia.
- **Qualidade verificada**: 0 valores nulos, 0 negativos; **349 duplicatas
  exatas (15%) identificadas e a remover na Fase 2**; distribuição de
  gases com cauda longa extrema (a normalização min-max pura da Seção 3.4
  pode precisar de ajuste — ex: log-transform antes do min-max).

### 2.2 Módulo de previsão temporal (Estágio 1 — LSTM)
- **Fonte original do TCC I** (Wang, Littler e Liu, 2023): confirmada como
  indisponível publicamente (dado proprietário, ligado à GE).
- **Alternativa investigada e descartada**: Mendeley Data (`98f4z3f8tx`) —
  apenas 1 de 105 transformadores tinha série temporal real longa o
  suficiente; demais eram medições pontuais ou agrupadas no mesmo ano.
- **Base adotada**: **Katser et al. (2022)**, Skoltech/Rosatom — dado real
  de campo de transformadores de usina nuclear, declarado explicitamente
  como "real-world data" pelos autores em publicação com afiliação
  acadêmica verificável ( .
  - 3.000 séries temporais (2.100 treino + 900 teste, split oficial dos autores)
  - 420 pontos por série, amostrados a cada 12h (~210 dias de monitoramento)
  - Validação executada (`src/preprocessing/validate_katser_data.py`):
    0 vazamento treino/teste, 0 duplicatas exatas, 0,7% de quase-duplicatas
    (aceitável), separação estatisticamente plausível entre classes de
    falha (com uma anomalia a discutir — ver ponto 4)

## 3. Por que abandonamos a simulação Monte Carlo (Plano B original)

A Seção 3.11 do TCC I já previa essa contingência caso nenhuma base real
fosse encontrada. Como conseguimos uma base real e validada (Katser et
al.), a simulação deixa de ser necessária como fonte primária. Isso é uma
melhoria em relação ao planejado — dado real em vez de sintético fortalece
a defesa perante a banca.

## 4. Decisão técnica pendente de aval — INCOMPATIBILIDADE DE GASES

A base Katser só disponibiliza **4 gases** (H2, CO, C2H4, C2H2), enquanto
a Seção 3.5.1 do TCC I especifica a LSTM com **7 variáveis**.

**Recomendação já adotada como padrão de trabalho** (a confirmar com a
orientadora): redefinir a LSTM para prever apenas os 4 gases disponíveis.
Na Engenharia de Atributos (Seção 3.6), o Grupo 3 (atributos temporais)
passa a cobrir só esses 4 gases; os outros 3 (CH4, C2H6, CO2) entram na
classificação apenas como valor observado (Grupo 1), sem previsão
temporal associada. Isso é uma limitação a documentar explicitamente no
texto, não um problema a esconder.

## 5. Observação a discutir: anomalia na base Katser

Na validação estatística, a classe "Normal" (classe 1) apresentou a MAIOR
variação de CO ao longo da série entre todas as classes — o esperado
seria o oposto. Duas hipóteses: (a) ruído real de campo, transformadores
"normais" também degradam lentamente e isso é esperado; ou (b) rótulo de
borda mal definido para parte dessa classe. **Sugestão**: mencionar essa
observação no texto como evidência de análise crítica dos dados, não como
defeito escondido.

## 6. Pontos que precisam do "sim" da orientadora, resumidos

1. Aprovar a correção da Seção 3.3 (nova proveniência da base de classificação).
2. Aprovar o uso da base Katser et al. (2022) como fonte real da LSTM,
   substituindo a contingência de simulação Monte Carlo da Seção 3.11.
3. Aprovar a redução da LSTM de 7 para 4 gases (ponto 4), com o ajuste
   correspondente na Engenharia de Atributos (Seção 3.6).
4. Validar se a anomalia da classe "Normal" (ponto 5) merece investigação
   adicional antes de seguir, ou se pode ser documentada como limitação.

## 7. O que já está pronto, independente da resposta da orientadora

- Repositório com estrutura completa (Fase 0)
- Ambas as bases baixadas, íntegras e versionadas
- Script de validação de dados reproduzível
- Checklist de validação de resultados (`reports/validation_checklist.md`)
  para uso em todas as fases seguintes — já serve como evidência de rigor
  metodológico para a banca
