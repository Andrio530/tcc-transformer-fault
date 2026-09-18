# Proveniência das bases de dados — Fase 1

Este documento registra a investigação de disponibilidade das bases descritas
na Seção 3.3 do TCC I, o que foi de fato encontrado, e a decisão adotada.
**Isso precisa ser validado com a Profa. Janaína antes da Fase 2.**

---

## 1. Base para o módulo de CLASSIFICAÇÃO (Estágio 2 — IGA-XGBoost)

### 1.1 O que o TCC I diz (Seção 3.3)
> "base compilada por Wu et al. (2021) a partir do dataset IEC 60599 [...]
> 430 amostras distribuídas em sete categorias"

### 1.2 O que foi encontrado na fonte primária
O artigo Wu et al. (2021) declara no *data availability statement* que os
dados vêm de **Kirkbas et al. (2020)**, DOI 10.1016/j.epsr.2020.106346 —
não são dados do próprio Wu et al.

Ao consultar Kirkbas et al. (2020) diretamente:
- **150 amostras** (125 treino + 25 teste), não 430.
- **6 classes**, não 7: NF (normal), PD, D1, D2, **T1&T2 combinados**, T3.
- Dados fornecidos pela TEIAS (operadora turca de transmissão) —
  **proprietários, sem repositório público de download**. O texto "publicly
  available" no data statement do Wu et al. se refere ao artigo ser
  publicado, não a um dataset baixável.

**Conclusão: a base "Wu et al. 2021 / 430 amostras / 7 classes" descrita no
TCC I não existe como tal e não está disponível para download.**

### 1.3 Alternativa pública encontrada e já integrada ao repositório

Localizamos e baixamos um dataset compilado, público, mantido no GitHub
(`alan-456/transformer-fault-dataset`), agora em
`data/external/dga_compiled_zh/`:

| Arquivo | Amostras | Classes | Observação |
|---|---|---|---|
| `dataset_2321_7classes.xlsx` | **2.321** | **7** (Normal, PD, D1, D2, T1, T2, T3) | Rótulos originais em chinês — já mapeados em `src/config.py` (`MAPA_ROTULOS_ZH`) |
| `dataset_589_6classes.xlsx` | 589 | 6 (sem Normal) | Subconjunto/variante |

**Proveniência declarada pelo mantenedor do repositório** (arquivo `DGA
dataset.pdf` incluso): compilação de dados de 8 dissertações de mestrado/
doutorado de universidades chinesas (Dalian University of Technology,
Shanghai Jiao Tong, Southeast University, Hunan University, entre outras),
dados de rede elétrica de Liaoning e Xiamen, e o dataset público **Enwen Li
(2019, IEEE DataPort, DOI 10.21227/h8g0-8z59)**.

**Vantagens**: volume real (2.321 amostras — 5x mais que o texto atual do
TCC), 7 classes batendo exatamente com a taxonomia da Seção 3.3, gratuito e
já baixado.

**Riscos a discutir com a orientadora**:
- Não é uma fonte única peer-reviewed — é uma compilação de múltiplas
  dissertações chinesas, sem controle de qualidade centralizado nem processo
  de revisão por pares do dataset em si (só dos trabalhos originais,
  individualmente).
- Os rótulos vieram em chinês; a tradução (Normal/PD/D1/D2/T1/T2/T3) foi
  feita por nós com base na nomenclatura técnica padrão (局部放电=descarga
  parcial, 低能放电=descarga baixa energia, etc.) — vale ela ser
  double-checada.
- Precisamos decidir se citamos isso como "dataset compilado de múltiplas
  fontes da literatura chinesa e do IEEE DataPort (Enwen Li, 2019)" na
  metodologia, em vez de "Wu et al. (2021)".

### 1.4 Checagem rápida de qualidade (já executada)

- **0 valores nulos**, **0 valores negativos** — bom sinal.
- **349 duplicatas exatas** (15% da base) nas 5 colunas de gases. Esperado,
  dado que a compilação reaproveita amostras clássicas repetidas em
  múltiplas dissertações-fonte (ex.: exemplos-padrão do Triângulo de Duval).
  **Ação obrigatória na Fase 2**: deduplicar antes do split treino/teste,
  ou corre risco real de vazamento de dados (mesma amostra em treino e
  teste simultaneamente).
- **Cauda longa extrema**: H2 vai de 0 a 92.600 ppm (mediana 45 ppm); mesma
  assimetria em todos os gases. A normalização min-max pura da Seção 3.4
  pode ficar dominada por outliers. Vale discutir com a orientadora se uma
  transformação log antes do min-max faz mais sentido aqui.

### 1.5 Decisão recomendada
Adotar o dataset de 2.321 amostras como base principal de classificação,
reescrevendo a Seção 3.3 do TCC I para refletir a proveniência real. Isso
na prática **melhora** o trabalho (mais dados, classes completas), mas exige
ajuste textual e vai precisar da aprovação da orientadora.

---

## 2. Base para o módulo de PREVISÃO TEMPORAL (Estágio 1 — LSTM)

### 2.1 O que o TCC I diz (Seção 3.3)
> "base de séries temporais de DGA disponibilizada por Wang, Littler e Liu
> (2023)"

### 2.2 O que foi encontrado
Manuscrito aceito (Queen's University Belfast, acesso aberto) confirma:
- O módulo LSTM do artigo usa **1.764 amostras reais** de um único
  transformador, coletadas a cada 4h entre 27/02/2014 e 16/01/2015 (~11
  meses), 5 gases.
- **Não há data availability statement** apontando repositório público.
  O financiamento do estudo cita a General Electric como parceira — dados
  parecem proprietários.

**Conclusão: esta base não está confirmadamente disponível.** Isso ativa a
contingência já prevista na Seção 3.11 do próprio TCC I.

### 2.3 Base do Mendeley Data — INSPECIONADA E DESCARTADA para a LSTM

Arquivo recebido do usuário e já integrado em
`data/external/mendeley_98f4z3f8tx/Base_de_Datos_Eng_5_2_2026_V1.csv`
(encoding latin-1, separador `;`, 1.866 registros × 48 colunas, 105
transformadores).

**Por que parecia promissora**: tem colunas `Transformer`, `Measurement
Number` e `Year`, sugerindo estrutura longitudinal, além de dados físico-
químicos ricos (furanos, umidade, rigidez dielétrica) além dos 7 gases.

**Por que foi descartada para o módulo LSTM** (checagem executada):

| Checagem | Resultado |
|---|---|
| Registros com `Year` preenchido | 57% nulos (1.059 de 1.866) |
| Transformadores com medições em ≥2 anos distintos | **2 de 91** |
| Transformadores com série cronológica real e longa | **1 único** (T93: 7 medições anuais, 1979–1985) |

O caso com mais "medições" (T25, 22 registros) tem todas as medições no
**mesmo ano**, com concentrações oscilando de forma não-monotônica e
padrões se repetindo entre medições distantes — indício de que são testes
de laboratório agrupados sob o mesmo código de transformador, não uma
série temporal de degradação real. **Não há timestamp fino o suficiente
para construir janelas deslizantes (Seção 3.5.1).**

**Achado adicional (afeta também a base de classificação, não só a LSTM)**:
a base não tem uma coluna única de classe de falha. Em vez disso, traz 4
colunas de diagnóstico geradas pelos próprios métodos tradicionais que o
TCC critica (Duval, Rogers, Dornenburg, Basic Gas Ratio), com alta taxa de
"Undefined"/"Unidentifiable Fault" (96% para Dornenburg, 53% para Basic Gas
Ratio). Usar isso como *ground truth* seria circular — o modelo estaria
sendo validado contra os baselines que deveria superar. **Confirma que esta
base não deve substituir a de classificação (2.321 amostras) já adotada.**

### 2.4 Base do Katser et al. (2022) — ENCONTRADA, VALIDADA E ADOTADA

Arquivo recebido do usuário (`archive.zip`, download manual do Kaggle) e
já integrado em `data/external/katser_npp_transformers/`:
- `data_train/` — 2.100 séries temporais (arquivos `.csv`)
- `data_test/` — 900 séries temporais (arquivos `.csv`)
- `labels_fdd_train.csv` / `labels_fdd_test.csv` — classe de falha por série
- `labels_rul_train.csv` / `labels_rul_test.csv` — vida útil remanescente por série

**Fonte primária confirmada**: Katser, Kozitsin, Raspopov e Mezhov (2022),
*"Machine Learning Methods for Anomaly Detection in Nuclear Power Plant
Power Transformers"*, arXiv 2211.11013 — Skolkovo Institute of Science and
Technology / Rosatom (Rússia). Os próprios autores declaram explicitamente:
*"this paper firstly introduces a **real-world data** with PT anomalies
which is publicly available at kaggle.com/competitions/transformer/data"*.

**Características**:
- 3.000 séries (2.100 treino + 900 teste — split oficial dos autores)
- 420 pontos por série, amostrados a cada 12h → ~210 dias de monitoramento
- 4 gases: H2, CO, C2H4, C2H2 (não os 7 da Seção 3.5.1 do TCC I — ver decisão abaixo)
- 4 classes: Normal, Descarga Parcial (PD), Descarga de Baixa Energia (D1),
  Sobreaquecimento Baixa Temperatura (T1)

**Validação executada** (`src/preprocessing/validate_katser_data.py`,
resultado completo em `reports/metrics/katser_validation_report.json`):

| Checagem | Resultado |
|---|---|
| Vazamento treino/teste | 0 IDs em comum |
| Consistência FDD ↔ RUL | 100% consistente |
| Arquivo ↔ label órfão | 0 |
| Duplicatas exatas | 0 de 3.000 |
| Quase-duplicatas (correlação >99,9%) | 57 de 8.265 pares checados (~0,7%, aceitável) |
| Separação estatística entre classes | Plausível, com uma anomalia a discutir (ver `reports/resumo_reuniao_orientadora.md`, item 5) |

**Limitação a resolver com a orientadora**: só 4 dos 7 gases da Seção
3.5.1. Ver decisão na Seção 2.6 abaixo.

### 2.5 Por que a simulação Monte Carlo foi ABANDONADA

A Seção 3.11 do TCC I previa a simulação Monte Carlo como contingência
apenas para o caso de nenhuma base real ser encontrada. Como o Katser et
al. (2022) é dado real, verificado e validado (Seção 2.4), **a simulação
deixou de ser necessária e não está mais em uso em nenhuma parte deste
projeto.** Isso é uma melhoria em relação ao planejamento original — dado
real de campo, em vez de sintético, fortalece a defesa perante a banca.

### 2.6 Decisão pendente: 4 gases (Katser) vs. 7 gases (Seção 3.5.1 do TCC I)

A LSTM precisa ser redefinida para prever apenas os 4 gases disponíveis
no Katser (H2, CO, C2H4, C2H2). Na Engenharia de Atributos (Seção 3.6), o
Grupo 3 (atributos temporais) passa a cobrir só esses 4; os outros 3
(CH4, C2H6, CO2) entram na classificação apenas como valor observado
(Grupo 1), sem previsão temporal associada. **Recomendação já adotada
como padrão de trabalho, pendente de confirmação da orientadora.**

---

## 3. Resumo para a reunião com a orientadora

1. Os números da Seção 3.3 (430 amostras / 7 classes / Wu et al.) **não
   correspondem à fonte real** (Kirkbas et al., 150 amostras, 6 classes,
   dado proprietário). Proposta: substituir pelo dataset compilado de
   2.321 amostras / 7 classes, já em mãos.
2. A base da LSTM (Wang, Littler e Liu, 2023) **não estava disponível**, e
   a primeira alternativa investigada (Mendeley Data, `98f4z3f8tx`) foi
   **descartada**. Mas a busca teve sucesso: **Katser et al. (2022)** é
   dado real, validado, e já substitui totalmente a base original — **a
   simulação Monte Carlo NÃO está mais em uso** (ver Seção 2.5).
3. Pedimos validação da orientadora sobre:
   - Aceitar a nova base de classificação e o texto revisado da Seção 3.3.
   - Aceitar a base Katser et al. (2022) como fonte real da LSTM.
   - Aceitar a redução de 7 para 4 gases na LSTM (Seção 2.6).
   - Revisar se T1/T2 deveriam permanecer separados na base de
     classificação (nossa base nova já traz os 3 níveis térmicos
     separados, diferente do Kirkbas que os combina — vantagem a mencionar).

Ver `reports/resumo_reuniao_orientadora.md` para a versão consolidada e
pronta para apresentação.
