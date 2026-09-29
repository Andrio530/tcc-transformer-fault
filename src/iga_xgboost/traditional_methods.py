"""
Métodos tradicionais de diagnóstico por DGA para comparação com o IGA-XGBoost.

Implementa:
  1. Método de Rogers — razões de gases (IEC 60599:2015, Tabela 1)
  2. Triângulo de Duval — Triângulo 1 (CH4, C2H4, C2H2) com as 7 zonas padrão

Estes métodos são aplicados sobre os valores brutos de gases em PPM
(pré-normalização), portanto recebem o CSV de teste original
(classification_test.csv) e não os arquivos normalizados da Fase 4.

Referências:
  - IEC 60599:2015, "Mineral oil-impregnated electrical equipment in service –
    Guide to the interpretation of dissolved and free gases analysis"
  - M. Duval, "A review of faults detectable by gas-in-oil analysis in
    transformers", IEEE Electrical Insulation Magazine, 18(3), 2002.
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA_PROCESSED  # noqa: E402

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Método de Rogers
# ---------------------------------------------------------------------------

def _razoes_rogers(h2: float, ch4: float, c2h2: float,
                   c2h4: float, c2h6: float) -> tuple[float, float, float]:
    """Calcula as três razões do Método de Rogers.

    R1 = CH4 / H2
    R2 = C2H2 / C2H4
    R3 = C2H4 / C2H6

    Divisão segura: retorna 0.0 quando denominador ≤ 0.
    """
    def _div(a: float, b: float) -> float:
        return a / b if b > 0 else 0.0

    return _div(ch4, h2), _div(c2h2, c2h4), _div(c2h4, c2h6)


def classificar_rogers(h2: float, ch4: float, c2h2: float,
                       c2h4: float, c2h6: float) -> str:
    """Classifica o tipo de falha usando o Método de Rogers (IEC 60599:2015).

    Tabela de decisão implementada (R1 = CH4/H2, R2 = C2H2/C2H4, R3 = C2H4/C2H6):

    ┌──────────────┬──────────────┬──────────────┬──────────────────────────┐
    │ R1           │ R2           │ R3           │ Diagnóstico              │
    ├──────────────┼──────────────┼──────────────┼──────────────────────────┤
    │ < 0.1        │ < 0.1        │ < 0.1        │ PD (descarga parcial)    │
    │ 0.1 – 1.0    │ < 0.1        │ < 1.0        │ Normal                   │
    │ > 1.0        │ < 0.1        │ < 1.0        │ T1 (térmico < 150°C)     │
    │ 0.1 – 1.0    │ < 0.1        │ 1.0 – 3.0    │ T2 (térmico 150-200°C)   │
    │ > 1.0        │ < 0.1        │ 1.0 – 3.0    │ T3 (térmico > 200°C)     │
    │ 0.1 – 1.0    │ 0.1 – 3.0    │ 1.0 – 3.0    │ D1 (descarga baixa E)    │
    │ 0.1 – 1.0    │ > 3.0        │ > 3.0        │ D2 (descarga alta E)     │
    │ 0.1 – 1.0    │ < 0.1        │ > 3.0        │ T3 (térmico alto)        │
    │ > 1.0        │ < 0.1        │ > 3.0        │ T3 (térmico > 200°C)     │
    │ (demais)     │              │              │ Normal (não enquadrado)   │
    └──────────────┴──────────────┴──────────────┴──────────────────────────┘

    Returns
    -------
    str
        Nome da classe ('Normal', 'PD', 'D1', 'D2', 'T1', 'T2', 'T3').
    """
    r1, r2, r3 = _razoes_rogers(h2, ch4, c2h2, c2h4, c2h6)

    # PD
    if r1 < 0.1 and r2 < 0.1 and r3 < 0.1:
        return "PD"

    # Normal
    if 0.1 <= r1 <= 1.0 and r2 < 0.1 and r3 < 1.0:
        return "Normal"

    # T1
    if r1 > 1.0 and r2 < 0.1 and r3 < 1.0:
        return "T1"

    # T2
    if 0.1 <= r1 <= 1.0 and r2 < 0.1 and 1.0 <= r3 <= 3.0:
        return "T2"

    # T3 (via R1 médio)
    if 0.1 <= r1 <= 1.0 and r2 < 0.1 and r3 > 3.0:
        return "T3"

    # T3 (via R1 alto)
    if r1 > 1.0 and r2 < 0.1 and r3 >= 1.0:
        return "T3"

    # D1
    if 0.1 <= r1 <= 1.0 and 0.1 <= r2 <= 3.0 and 1.0 <= r3 <= 3.0:
        return "D1"

    # D2
    if r2 > 3.0 and r3 > 3.0:
        return "D2"

    # Não enquadrado — retorna Normal por conservadorismo
    return "Normal"


# ---------------------------------------------------------------------------
# 2. Triângulo de Duval (Triangle 1)
# ---------------------------------------------------------------------------

def _percentuais_duval(ch4: float, c2h4: float, c2h2: float) -> tuple[float, float, float]:
    """Converte concentrações para percentuais relativos ao total (CH4+C2H4+C2H2).

    Retorna (%CH4, %C2H4, %C2H2). Se o total for 0, retorna (100, 0, 0).
    """
    total = ch4 + c2h4 + c2h2
    if total <= 0:
        return 100.0, 0.0, 0.0
    return 100.0 * ch4 / total, 100.0 * c2h4 / total, 100.0 * c2h2 / total


def classificar_duval(ch4: float, c2h4: float, c2h2: float) -> str:
    """Classifica o tipo de falha usando o Triângulo de Duval (Triangle 1).

    Zonas do Triângulo de Duval (IEC 60599, Duval 2002):
    Os limites são expressos em %C2H2 (eixo x) e %C2H4 (eixo y).

    PD  : %C2H2 < 4  e  %C2H4 < 10  e  %CH4 > 80
    T1  : %C2H2 < 4  e  %C2H4 < 10  (não PD)
    T2  : %C2H2 < 4  e  10 ≤ %C2H4 ≤ 50
    T3  : %C2H2 < 15 e  %C2H4 > 50
    D1  : %C2H2 ≥ 23
    D2  : 13 ≤ %C2H2 < 23  e  %C2H4 ≥ 13
    DT  : 13 ≤ %C2H2 < 23  e  %C2H4 < 13  (misto D+T → mapeado para D1)

    Nota: 'DT' (zona mista) não corresponde a uma classe IEC padrão.
    Por conservadorismo, é mapeado para 'D1' (descarga de baixa energia).
    'Normal' não é uma zona do Triângulo de Duval; amostras com todos os
    gases próximos de zero são identificadas previamente por limiar.

    Parameters
    ----------
    ch4, c2h4, c2h2 : float
        Concentrações brutas em PPM.

    Returns
    -------
    str
        Nome da classe.
    """
    pch4, pc2h4, pc2h2 = _percentuais_duval(ch4, c2h4, c2h2)

    # Pré-classificação: se todas as concentrações forem muito baixas → Normal
    if ch4 < 1.0 and c2h4 < 1.0 and c2h2 < 1.0:
        return "Normal"

    # D1: %C2H2 ≥ 23
    if pc2h2 >= 23.0:
        return "D1"

    # D2: 13 ≤ %C2H2 < 23 e %C2H4 ≥ 13
    if 13.0 <= pc2h2 < 23.0 and pc2h4 >= 13.0:
        return "D2"

    # DT (zona mista): 13 ≤ %C2H2 < 23 e %C2H4 < 13 → mapeado para D1
    if 13.0 <= pc2h2 < 23.0 and pc2h4 < 13.0:
        return "D1"

    # Zona térmica com %C2H2 < 13
    if pc2h2 < 4.0:
        # PD: %C2H4 < 10 e %CH4 > 80
        if pc2h4 < 10.0 and pch4 > 80.0:
            return "PD"
        # T1: %C2H4 < 10
        if pc2h4 < 10.0:
            return "T1"
        # T2: %C2H4 entre 10 e 50
        if 10.0 <= pc2h4 <= 50.0:
            return "T2"
        # T3: %C2H4 > 50
        return "T3"

    # %C2H2 entre 4 e 13
    if pc2h4 > 50.0:
        return "T3"
    if pc2h4 >= 13.0:
        return "D2"

    # Fallback
    return "T1"


# ---------------------------------------------------------------------------
# 3. Avaliação dos métodos tradicionais no conjunto de teste
# ---------------------------------------------------------------------------

def avaliar_metodos_tradicionais(
    caminho_csv_teste: Path | None = None,
    classes_interesse: list[str] | None = None,
) -> dict:
    """Aplica Rogers e Duval no conjunto de teste e retorna métricas.

    Carrega o arquivo `classification_test.csv` (gases em PPM bruto, sem
    normalização) para garantir que os limites físicos dos métodos sejam
    aplicados nas escalas corretas.

    Parameters
    ----------
    caminho_csv_teste : Path | None
        Caminho para o CSV de teste bruto. Se None, usa o padrão em DATA_PROCESSED.
    classes_interesse : list[str] | None
        Classes a incluir no relatório. Se None, usa todas as presentes.

    Returns
    -------
    resultados : dict
        Dicionário com métricas de Rogers e Duval (accuracy, f1_macro, report).
    """
    if caminho_csv_teste is None:
        caminho_csv_teste = DATA_PROCESSED / "classification_test.csv"

    if not caminho_csv_teste.exists():
        raise FileNotFoundError(
            f"Arquivo de teste não encontrado: '{caminho_csv_teste}'. "
            "Execute src/preprocessing/run_preprocessing.py antes."
        )

    df = pd.read_csv(caminho_csv_teste)
    y_true = df["fault_type"].values

    if classes_interesse is None:
        classes_interesse = sorted(df["fault_type"].unique().tolist())

    # ---- Rogers ----
    y_rogers = df.apply(
        lambda r: classificar_rogers(
            h2=r["H2"], ch4=r["CH4"], c2h2=r["C2H2"],
            c2h4=r["C2H4"], c2h6=r["C2H6"],
        ),
        axis=1,
    ).values

    # ---- Duval ----
    y_duval = df.apply(
        lambda r: classificar_duval(ch4=r["CH4"], c2h4=r["C2H4"], c2h2=r["C2H2"]),
        axis=1,
    ).values

    resultados: dict = {}
    for nome, y_pred in [("Rogers", y_rogers), ("Duval", y_duval)]:
        acc = float(accuracy_score(y_true, y_pred))
        f1  = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        report = classification_report(
            y_true, y_pred,
            labels=classes_interesse,
            zero_division=0,
            output_dict=True,
        )
        cm = confusion_matrix(y_true, y_pred, labels=classes_interesse).tolist()

        resultados[nome] = {
            "accuracy": acc,
            "f1_macro": f1,
            "report":   report,
            "confusion_matrix": cm,
            "classes": classes_interesse,
        }
        logger.info(
            "%s — Acurácia=%.4f | F1-macro=%.4f",
            nome, acc, f1,
        )

    return resultados
