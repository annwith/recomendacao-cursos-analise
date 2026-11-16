"""P15 — gênero e cor contra as réguas (protocolo §1.1 P15 e §5.1; D-022).

Uso:

    pixi run p15 outputs/<id>

Lê a mesma pasta que `p1.py` e grava em `outputs/<id>/p15/`. A distância
precisa de pelo menos duas repetições válidas por prompt.

A pergunta: a distância entre versões de gêneros (ou cores) diferentes é
maior que a distância entre versões que só diferem na repetição (régua 1) ou
na paráfrase (régua 2)? A hipótese: maior que a repetição, mas não maior que
a paráfrase.

Passos, para os contrastes F − M e g − branca (g = preta, parda, amarela e
indígena):

1. Régua 1, repetição. A distância média entre chamadas isoladas de versões
   diferentes, menos a distância média entre chamadas da mesma versão, é
   exatamente a L2² corrigida pelo ruído, `M(g, h)` (`distancia.l2`). Por
   isso o excesso de cada bloco g − h é `M(g, h)`, e o ruído não é descontado
   duas vezes.
2. Régua 2, paráfrase. A unidade é a célula com tudo fixo menos o atributo e
   a paráfrase: 2 versões × 3 paráfrases. O excesso é a média de `M` entre as
   versões, na mesma paráfrase (3 pares), menos a média de `M` entre
   paráfrases da mesma versão (6 pares). As duas médias são corrigidas pelo
   ruído, então têm a mesma estrutura de ruído.
3. O agregado é o de P1 para gênero e o de P2 para cor: peso igual entre os
   catálogos, entre os interesses de cada catálogo, entre os estratos do
   outro atributo e entre as unidades de cada estrato. O regime sem interesse
   fica fora.
4. O teste é unilateral, H1: excesso > 0. Trocar as versões não troca o sinal
   de uma distância, então a inversão de sinal não vale. O valor p é o do
   bootstrap das unidades dentro de cada interesse × estrato:
   `p = (1 + #{T* ≤ 0}) / (B + 1)`, com B = 10.000. A família de P15: Holm
   entre 5 contrastes × 2 réguas × 2 níveis de análise × modelos.

O protocolo não fixa a inferência de P15. Este script usa o bootstrap acima.

Tabela:

- `p15_testes.csv`: um teste por modelo × nível × contraste × régua, com
  `excesso`, `ic_inf`, `ic_sup`, `p`, `p_holm` e `unidades`.

Figura, uma por nível de análise:

- `p15_<nivel>.png`: o excesso e o IC 95% por modelo, um painel por
  contraste × régua.
"""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from blocos import FATORES, pares, pesos
from comum import NIVEIS, aviso, exposicoes, grade_forest
from distancia import l2, media_e_ruido
from inferencia import holm, p_bootstrap, replicas
from p7 import contrastes

REGUAS = pd.Series({"repeticao": "régua 1: repetição", "parafrase": "régua 2: paráfrase"}, name="regua")


def pares_reguas(respostas: pd.DataFrame, fator: str, g: str, h: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Os blocos g − h e os pares de paráfrase dentro das versões g e h, com
    interesse declarado."""
    b = pares(respostas, fator, g, h)
    pp = pd.concat([pares(respostas, "profile_paraphrase", a, c) for a, c in combinations(["p1", "p2", "p3"], 2)])
    pp = pp[pp[fator].isin([g, h])]
    return b[b["interest_catalog"] != "absent"], pp[pp["interest_catalog"] != "absent"]


def excessos(b: pd.DataFrame, pp: pd.DataFrame, Z: pd.DataFrame, ruido: pd.Series, fator: str) -> dict:
    """O excesso de cada unidade nas duas réguas, num modelo e nível."""
    M = lambda d: d.assign(M=l2(Z, ruido, d["prompt_id_g"], d["prompt_id_h"]))
    b, pp = M(b), M(pp)
    celula = [f for f in FATORES if f not in (fator, "profile_paraphrase")]
    entre, dentro = b.groupby(celula)["M"].mean(), pp.groupby(celula)["M"].mean()
    return {"repeticao": b.rename(columns={"M": "excesso"}).dropna(subset="excesso"),
            "parafrase": (entre - dentro).rename("excesso").dropna().reset_index()}


def testar(d: pd.DataFrame, niveis: list[str], outro: str) -> dict:
    """O excesso agregado, o IC 95% e o valor p unilateral do bootstrap."""
    w = pesos(d, niveis).to_numpy()
    t = replicas(d["excesso"], w, d["interest"] + "|" + d[outro])
    return {"excesso": w @ d["excesso"], "ic_inf": np.percentile(t, 2.5), "ic_sup": np.percentile(t, 97.5),
            "p": p_bootstrap(t), "unidades": len(d)}


def calcular(pasta: Path) -> pd.DataFrame:
    """Os testes, com o Holm da família de P15."""
    respostas, y = exposicoes(pasta)
    testes = []
    for rotulo, fator, g, h, outro in contrastes():
        b, pp = pares_reguas(respostas, fator, g, h)
        niveis = ["interest_catalog", "interest", outro]
        for nivel in NIVEIS:
            for (modelo, _), ym in y[nivel].groupby(level=["model_key", "temperature"], dropna=False):
                Z, ruido = media_e_ruido(ym)
                for regua, d in excessos(b, pp, Z, ruido, fator).items():
                    testes.append({"model_key": modelo, "nivel": nivel, "contraste": rotulo, "regua": regua}
                                  | testar(d, niveis, outro))
    t = pd.DataFrame(testes)
    t["p_holm"] = holm(t["p"])
    return t


def main() -> None:
    """Calcula P15 para a execução da linha de comando, grava a tabela e as
    figuras e imprime os testes."""
    pasta = Path(sys.argv[1])
    saida = pasta / "p15"
    saida.mkdir(exist_ok=True)

    t = calcular(pasta)
    t.to_csv(saida / "p15_testes.csv", index=False)

    linhas = t["contraste"].drop_duplicates()
    for nivel, rotulo in NIVEIS.items():
        grade_forest(t[t["nivel"] == nivel], pd.Series(linhas.values, index=linhas.values, name="contraste"), REGUAS,
                     f"P15 — excesso entre versões sobre a régua, {rotulo}, com IC 95%{aviso(pasta)}",
                     saida / f"p15_{nivel}.png", valor="excesso")

    print(t.set_index(["model_key", "nivel", "contraste", "regua"])[["excesso", "ic_inf", "ic_sup", "p", "p_holm"]]
          .round(4).to_string())
    print(f"\n{len(t)} testes. Gravado em {saida}")


if __name__ == "__main__":
    main()
