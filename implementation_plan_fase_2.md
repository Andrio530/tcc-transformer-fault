# Fase 2 — Pipeline de Pré-processamento

Pipeline de pré-processamento para as duas bases de dados do TCC II (classificação DGA + séries temporais Katser), preparando os dados para os Estágios 1 (LSTM) e 2 (IGA-XGBoost).

## Decisões confirmadas nesta revisão

> [!NOTE]
> Pontos já discutidos e confirmados pelo autor:
> 1. **Duplicatas conflitantes**: remover **ambas** as ocorrências (≈20 amostras extras removidas). ✅
> 2. **Log-transform**: usar `log1p` + MinMaxScaler, mas **mover para a Fase 4** (pós-engenharia de atributos). Os dados da Fase 2 saem em **ppm bruto**. Motivo: as razões IEC 60599 (CH4/H2, C2H2/C2H4 etc.) precisam ser calculadas sobre valores reais, não transformados.
> 3. **Janela deslizante `w`**: implementar gerador parametrizado agora, testar `w ∈ {10, 20, 30, 50}` experimentalmente na Fase 3. ✅
> 4. **Razão CO2/CO removida**: impossível de calcular — nenhuma base tem CO e CO2 simultaneamente.
> 5. **Constante `GASES` (7 gases)**: renomeada para `GASES_REFERENCIA_TCC_I` — é só referência teórica, não deve ser usada em código funcional.
> 6. **Split Katser**: split aleatório estratificado por `category`, **não** por ordem de ID. A ordem cronológica (walk-forward) aplica-se apenas dentro de cada série de 420 pontos, não entre séries diferentes.

---

## Proposed Changes

Os arquivos estão organizados por ordem de execução do pipeline. Cada script é independente, lê de `data/external/` e escreve em `data/processed/`.

---

### Componente 1: Atualização do Config

#### [MODIFY] [config.py](file:///c:/Users/andriogabriel.epping/Desktop/tcc-transformer-fault/src/config.py)

Ajustes na configuração central:

1. **`GASES` → `GASES_REFERENCIA_TCC_I`**: Renomear para deixar explícito que os 7 gases são referência teórica do TCC I. Adicionar comentário de que NÃO deve ser usada em código funcional — as constantes operacionais são `CLASSIFICATION_GASES` e `KATSER_GASES`.

2. **Renomear `GASES_5` → `CLASSIFICATION_GASES`**: Nome mais descritivo, mantém os 5 gases `["H2", "CH4", "C2H6", "C2H4", "C2H2"]`.

3. **Adicionar `KATSER_GASES`**: `["H2", "CO", "C2H4", "C2H2"]` — os 4 gases da base Katser (remove hardcode de `validate_katser_data.py`).

4. **Remover `CO2/CO` de `RAZOES_IEC60599`**: Já estava comentada, mas limpar — manter apenas as 4 razões calculáveis:
   ```python
   RAZOES_IEC60599 = ["CH4/H2", "C2H2/C2H4", "C2H4/C2H6", "C2H2/CH4"]
   ```

5. **Adicionar constantes novas**:
   - `KATSER_CLASSES = {1: "Normal", 2: "PD", 3: "D1", 4: "T1"}` — mapeamento das categorias numéricas
   - `KATSER_DIR = DATA_EXTERNAL / "katser_npp_transformers"` — caminho para evitar hardcode
   - `CLASSIFICATION_FILE = DATA_EXTERNAL / "dga_compiled_zh" / "dataset_2321_7classes.xlsx"`
   - `JANELAS_CANDIDATAS = [10, 20, 30, 50]` — tamanhos de janela a testar na Fase 3
   - `SPLIT_VAL_KATSER = 0.15` — fração de validação dentro do treino Katser

6. **Remover `OUTLIER_PERCENTILE`**: Não será aplicado na Fase 2 — nenhum clipping de outliers planejado (os outliers são reais, a cauda longa será tratada pelo log1p na Fase 4).

---

### Componente 2: Pré-processamento da Base de Classificação

#### [NEW] [preprocess_classification.py](file:///c:/Users/andriogabriel.epping/Desktop/tcc-transformer-fault/src/preprocessing/preprocess_classification.py)

Script principal para a base de classificação (Estágio 2). Execução sequencial:

1. **Carga e tradução de rótulos**: Lê `dataset_2321_7classes.xlsx`, aplica `MAPA_ROTULOS_ZH` da config para traduzir a coluna `故障类型` → `fault_type`.

2. **Deduplicação** (obrigatória, cf. HANDOFF_PROMPT §3.1):
   - Identifica duplicatas exatas nos 5 gases (`CLASSIFICATION_GASES`).
   - Duplicatas com **mesma classe**: mantém a primeira, remove as demais (~301 grupos, ~349 linhas removidas).
   - Duplicatas com **classe conflitante** (10 grupos): remove **todas** as ocorrências (~20 linhas adicionais). ← **Confirmado**
   - Salva log detalhado do que foi removido em `data/processed/dedup_report.json`.

3. **Split estratificado treino/val/teste** (70/15/15, cf. `config.py`):
   - Estratificado por `fault_type` para manter proporção de classes.
   - Split aleatório com seed fixa = 42.
   - Salva: `classification_train.csv`, `classification_val.csv`, `classification_test.csv`.

4. **SMOTE** (cf. TCC §3.4 — só no treino):
   - Aplica SMOTE apenas no conjunto de treino para balancear classes minoritárias (T1: ~118, T2: ~133, PD: ~158 vs. Normal: ~740).
   - Salva `classification_train_smote.csv` separadamente (o treino original sem SMOTE fica disponível).

> [!IMPORTANT]
> **Mudança em relação ao plano anterior**: A normalização (`log1p` + MinMaxScaler) **NÃO** é feita nesta fase. Os CSVs de saída contêm gases em **ppm bruto**. A normalização será aplicada na **Fase 4**, depois do cálculo das razões IEC 60599 que precisam de valores reais.

**Saídas em `data/processed/`:**

| Arquivo | Descrição |
|---|---|
| `classification_train.csv` | Treino sem SMOTE, **ppm bruto** |
| `classification_train_smote.csv` | Treino com SMOTE, **ppm bruto** |
| `classification_val.csv` | Validação, **ppm bruto** |
| `classification_test.csv` | Teste, **ppm bruto** |
| `dedup_report.json` | Relatório da deduplicação |

> [!NOTE]
> O scaler (`classification_scaler.pkl`) será criado na Fase 4, não aqui.

---

### Componente 3: Pré-processamento da Base Katser (Séries Temporais)

#### [NEW] [preprocess_katser.py](file:///c:/Users/andriogabriel.epping/Desktop/tcc-transformer-fault/src/preprocessing/preprocess_katser.py)

Script principal para a base Katser (Estágio 1). Execução sequencial:

1. **Carga**: Lê todos os 3.000 CSVs + labels FDD. Cada série = 420 timesteps × 4 gases. Os dados já parecem estar em escala normalizada (valores na faixa 0–0.04), o que é consistente com pré-processamento feito pelos autores originais.

2. **Split treino/validação** (dentro das 2.100 séries de treino):
   - Separa 15% das séries de treino como validação (~315 séries).
   - **Split aleatório estratificado** por `category` (1=Normal, 2=PD, 3=D1, 4=T1) com seed fixa = 42. ← **Mudança: não usar ordem de ID**
   - Motivo: a suposição de que IDs são cronológicos entre séries diferentes não é sustentada — cada série é um equipamento independente. A cronologia (walk-forward) aplica-se apenas *dentro* de cada série de 420 pontos.
   - O conjunto de teste oficial (900 séries) permanece intocado.

3. **Gerador de janelas deslizantes**:
   - Função parametrizada `criar_janelas(serie, w, h=1)` onde `w` = tamanho da janela de entrada e `h` = horizonte de previsão.
   - Para cada série de 420 timesteps, gera `420 − w − h + 1` amostras de (X, y) onde X = janela de `w` timesteps e y = próximo(s) timestep(s).
   - **Não executa para um `w` fixo agora** — salva as séries processadas e a função de janelamento para ser chamada na Fase 3 com diferentes valores de `w`.

4. **Persistência**:
   - Salva arrays NumPy comprimidos (`.npz`): `katser_train.npz`, `katser_val.npz`, `katser_test.npz`, cada um com `series` (array 3D: n_series × 420 × 4) e `labels` (array 1D: n_series).

**Saídas em `data/processed/`:**

| Arquivo | Descrição |
|---|---|
| `katser_train.npz` | Séries de treino (~1.785 séries × 420 × 4) |
| `katser_val.npz` | Séries de validação (~315 séries × 420 × 4) |
| `katser_test.npz` | Séries de teste (900 × 420 × 4, intocado) |
| `katser_split_report.json` | Distribuição de classes por split |

---

### Componente 4: Módulo de Janelas Deslizantes (reutilizável)

#### [NEW] [windowing.py](file:///c:/Users/andriogabriel.epping/Desktop/tcc-transformer-fault/src/preprocessing/windowing.py)

Módulo reutilizável com a lógica de janelamento, separado para ser importado tanto pelo pré-processamento quanto pela Fase 3 (LSTM):

- `criar_janelas(serie: np.ndarray, w: int, h: int = 1) -> tuple[np.ndarray, np.ndarray]` — gera pares (X, y) a partir de uma série.
- `criar_dataset_janelado(series: np.ndarray, w: int, h: int = 1) -> tuple[np.ndarray, np.ndarray]` — aplica `criar_janelas` a um batch de séries e concatena.

---

### Componente 5: Script Orquestrador

#### [NEW] [run_preprocessing.py](file:///c:/Users/andriogabriel.epping/Desktop/tcc-transformer-fault/src/preprocessing/run_preprocessing.py)

Script de entrada única que executa todo o pipeline:

```bash
python -m src.preprocessing.run_preprocessing
```

Chama `preprocess_classification` e `preprocess_katser` em sequência, com logging e tempo de execução. Permite executar cada um isoladamente via flag (`--classification`, `--katser`).

---

## Resumo das diferenças vs. plano anterior

| # | Aspecto | Plano anterior | Plano revisado |
|---|---------|----------------|----------------|
| 1 | Duplicatas conflitantes | Remover ambas (proposta) | Remover ambas (**confirmado**) |
| 2 | Normalização log1p+minmax | Na Fase 2 (pré-processamento) | **Movida para Fase 4** (pós-razões IEC) |
| 3 | Saída CSVs classificação | Valores normalizados [0,1] | **PPM bruto** |
| 4 | Scaler `.pkl` | Criado na Fase 2 | **Criado na Fase 4** |
| 5 | Razão CO2/CO | Comentada no config | **Removida definitivamente** |
| 6 | `GASES` (7 gases) | Constante operacional | **Renomeada** para `GASES_REFERENCIA_TCC_I` (só doc) |
| 7 | `GASES_5` | Nome genérico | **Renomeada** para `CLASSIFICATION_GASES` |
| 8 | Split Katser | Ordem de ID (cronológico) | **Aleatório estratificado** por `category` |
| 9 | Janela `w` | Testar na Fase 3 | Testar na Fase 3 (**confirmado**) |

---

## Verification Plan

### Automated Tests

```bash
# Executar o pipeline completo
python -m src.preprocessing.run_preprocessing

# Verificar integridade dos outputs
python -c "
import pandas as pd, numpy as np, json

# 1. Classificação: sem duplicatas no resultado
train = pd.read_csv('data/processed/classification_train.csv')
val = pd.read_csv('data/processed/classification_val.csv')
test = pd.read_csv('data/processed/classification_test.csv')
total = len(train) + len(val) + len(test)
print(f'Train: {len(train)}, Val: {len(val)}, Test: {len(test)}, Total: {total}')

# 2. Dados em ppm bruto (não normalizados)
gases = ['H2', 'CH4', 'C2H6', 'C2H4', 'C2H2']
assert train[gases].max().max() > 1.0, 'Dados devem estar em ppm bruto, não normalizados'

# 3. SMOTE: treino balanceado tem classes equilibradas
smote = pd.read_csv('data/processed/classification_train_smote.csv')
print(f'SMOTE class dist: {smote[\"fault_type\"].value_counts().to_dict()}')

# 4. Katser: shapes corretos
kt = np.load('data/processed/katser_train.npz')
kv = np.load('data/processed/katser_val.npz')
kte = np.load('data/processed/katser_test.npz')
print(f'Katser train: {kt[\"series\"].shape}, val: {kv[\"series\"].shape}, test: {kte[\"series\"].shape}')
assert kte['series'].shape[0] == 900, 'Teste Katser deve ter 900 séries'

# 5. Sem overlap entre splits Katser
n_total = kt['series'].shape[0] + kv['series'].shape[0] + kte['series'].shape[0]
assert n_total == 3000, f'Total de séries deve ser 3000, got {n_total}'

# 6. Estratificação: proporção de classes similar entre splits
report = json.load(open('data/processed/katser_split_report.json'))
print(json.dumps(report, indent=2))

# 7. Relatório de deduplicação
dedup = json.load(open('data/processed/dedup_report.json'))
print(f'Dedup report: {dedup}')
"
```

### Manual Verification

- Conferir que `dedup_report.json` reporta ~349 duplicatas removidas + ~20 conflitantes.
- Conferir que os CSVs de classificação estão em **ppm bruto** (valores >> 1 para H2, C2H4 etc.).
- Conferir que o split estratificado mantém proporção de classes similar em treino/val/teste.
- Verificar que o split Katser é aleatório estratificado (não sequencial por ID).
- Verificar que nenhuma série do teste oficial do Katser (900) aparece no treino ou validação.
