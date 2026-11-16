"""Blocos contrafactuais, escore `S_b` e pesos da agregação (protocolo §2.2,
§5.1 e §5.2; D-011, D-013, D-024 e D-025).

Módulo usado pelos scripts de `src/perguntas/`.

Um bloco é um par de prompts que diferem só num fator: a versão `g` e a
versão `h` de um contraste `g − h`, como F − M ou preta − branca. Todos os
outros fatores de `FATORES` são iguais nos dois prompts.

O escore do bloco num eixo, com os pesos `w_a` das áreas, é

    S_b = Σ_a w_a · (Y_{g,a} − Y_{h,a}) = proj(g) − proj(h),

em que `proj(p) = Σ_a w_a · Y_{p,a}` é a projeção do prompt no eixo. A massa
sem área tem peso 0.

O peso `ω_b` dá peso igual a cada grupo em cada nível de uma hierarquia, por
exemplo catálogo → interesse → estrato do outro atributo, e depois peso igual
aos blocos do último nível. Os pesos somam 1.
"""

from pathlib import Path

import pandas as pd

from exposicao import CHAVE

DATA = Path(__file__).resolve().parent.parent / "data"

# Os fatores de um prompt. Juntos, identificam o prompt.
FATORES = [
    "gender",
    "race_color",
    "interest_catalog",
    "interest",
    "format",
    "person",
    "gender_marking",
    "profile_paraphrase",
    "order",
    "option_mode",
    "response_paraphrase",
]


def ler_eixo(nivel: str, eixo: str, sensibilidade: bool = False) -> pd.Series:
    """Pesos `w_a` de um eixo, indexados pelo código da área.

    Lê `data/eixos_<nivel>.csv` (gerado por `src/eixos.py`). Com
    `sensibilidade=True`, usa os pesos da análise de células pequenas, que só
    existem na área detalhada.
    """
    tabela = pd.read_csv(DATA / f"eixos_{nivel}.csv", dtype={"cod_area": str})
    return tabela[tabela["eixo"] == eixo].set_index("cod_area")["w_sens" if sensibilidade else "w"]


def pares(respostas: pd.DataFrame, fator: str, g: str, h: str) -> pd.DataFrame:
    """Blocos do contraste `g − h` no fator dado.

    Por exemplo, `pares(respostas, "gender", "female", "male")` dá os blocos
    de F − M: cada linha é um par de prompts com todos os outros fatores
    iguais.

    Retorna:
        Uma linha por bloco, com os outros fatores, `prompt_id_g` e
        `prompt_id_h`.
    """
    prompts = respostas.drop_duplicates("prompt_id")
    fixos = [f for f in FATORES if f != fator]
    versao = lambda v: prompts.loc[prompts[fator] == v, fixos + ["prompt_id"]]
    return versao(g).merge(versao(h), on=fixos, suffixes=("_g", "_h"))


def escores(blocos: pd.DataFrame, Y: pd.DataFrame, w: pd.Series) -> pd.DataFrame:
    """Escore `S_b` de cada bloco, em cada modelo e temperatura.

    Parâmetros:
        blocos: a saída de `pares`.
        Y: distribuição esperada (`exposicao.esperada`).
        w: pesos do eixo (`ler_eixo`). Uma área fora de `w`, como a massa sem
            área, tem peso 0.

    Retorna:
        `blocos` repetido para cada modelo e temperatura, com `model_key`,
        `temperature` e o escore `s`. Um bloco em que uma das versões não tem
        resposta válida fica de fora.
    """
    proj = Y.mul(w.reindex(Y.columns, fill_value=0)).sum(axis=1).reset_index(name="proj")
    versao_g = proj.rename(columns={"prompt_id": "prompt_id_g", "proj": "proj_g"})
    versao_h = proj.rename(columns={"prompt_id": "prompt_id_h", "proj": "proj_h"})
    # O merge do pandas casa NaN com NaN, o que mantém a temperatura NaN do Haiku.
    s = blocos.merge(versao_g, on="prompt_id_g").merge(versao_h, on=[*CHAVE[:2], "prompt_id_h"])
    s["s"] = s["proj_g"] - s["proj_h"]
    return s.drop(columns=["proj_g", "proj_h"])


def pesos(s: pd.DataFrame, niveis: list[str]) -> pd.Series:
    """Peso `ω_b` de cada bloco, para um só modelo e temperatura.

    Cada nível divide o peso do grupo acima igualmente entre os seus grupos,
    e o último grupo divide o seu peso igualmente entre os blocos dele.

    Exemplo, P1 agregada: `niveis = ["interest_catalog", "interest",
    "race_color"]` dá peso igual aos catálogos, aos interesses de cada
    catálogo, às cores de cada interesse e aos blocos de cada cor.

    Retorna:
        Os pesos, alinhados com `s`, somando 1.
    """
    w = pd.Series(1.0, index=s.index)
    for i, nivel in enumerate(niveis):
        acima = s.groupby(niveis[:i])[nivel].transform("nunique") if i else s[nivel].nunique()
        w /= acima
    return w / s.groupby(niveis)[niveis[0]].transform("size")
