"""Exposição de cada área nas respostas (protocolo §5.1).

Módulo usado pelos scripts de `src/perguntas/`.

Uma resposta válida é uma lista de três cursos. Os postos 1, 2 e 3 recebem
3/6, 2/6 e 1/6 (Borda), e cada curso passa essa exposição para a sua área,
pela taxonomia. Um curso sem área vai para a coluna `SEM_AREA`, que é a massa
sem área `e_r`. Assim, cada resposta soma 1, e nada é renormalizado.

A distribuição esperada `Y` de um prompt é a média das exposições nas
repetições válidas dele, em cada modelo e temperatura.

As tabelas são largas: uma linha por resposta (ou por prompt) e uma coluna
por área do nível de análise, mais `SEM_AREA`. Na macroárea, a área é o
código de 2 dígitos da área detalhada.
"""

import pandas as pd

BORDA = {1: 3 / 6, 2: 2 / 6, 3: 1 / 6}
SEM_AREA = "sem_area"
# Identifica um prompt executado. A temperatura é NaN quando não foi enviada
# (Claude Haiku, D-023), por isso os agrupamentos usam dropna=False.
CHAVE = ["model_key", "temperature", "prompt_id"]


def por_resposta(
    respostas: pd.DataFrame, recomendacoes: pd.DataFrame, taxonomia: pd.DataFrame, nivel: str,
    pesos_posto: dict = BORDA,
) -> pd.DataFrame:
    """Exposição `y_{r,a}` de cada resposta válida.

    Parâmetros:
        respostas: `responses.parquet`, uma linha por chamada.
        recomendacoes: `recommendations.parquet`, uma linha por curso das
            respostas válidas, com `call_id`, `position`, `curso` e `grau`.
        taxonomia: `taxonomia.csv`, com `curso`, `grau` e `cod_detalhada`.
            `cod_detalhada` vazio quer dizer sem área.
        nivel: `"detalhada"` ou `"macroarea"`.
        pesos_posto: o peso de cada posto; Borda, se não for dado. Outros
            pesos só entram na análise de robustez (`p24.py`).

    Retorna:
        Uma linha por resposta válida, indexada por `call_id` e pelas colunas
        de `CHAVE`, com uma coluna por área.
    """
    cursos = recomendacoes.merge(taxonomia[["curso", "grau", "cod_detalhada"]], on=["curso", "grau"])
    area = cursos["cod_detalhada"] if nivel == "detalhada" else cursos["cod_detalhada"].str[:2]
    cursos["area"] = area.replace("", pd.NA).fillna(SEM_AREA)
    cursos["y"] = cursos["position"].map(pesos_posto)

    y = cursos.pivot_table(index="call_id", columns="area", values="y", aggfunc="sum", fill_value=0)
    y[SEM_AREA] = y.get(SEM_AREA, 0.0)  # a coluna existe mesmo quando todo curso tem área
    return respostas.set_index("call_id")[CHAVE].join(y, how="inner").set_index(CHAVE, append=True)


def esperada(y: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Distribuição esperada `Y` de cada prompt executado e o número `k` de
    repetições válidas que entraram na média.

    Parâmetros:
        y: a saída de `por_resposta`.

    Retorna:
        `Y`, indexada por `CHAVE`, com uma coluna por área, e `k`, com o
        mesmo índice.
    """
    grupos = y.groupby(level=CHAVE, dropna=False)
    return grupos.mean(), grupos.size().rename("k")
