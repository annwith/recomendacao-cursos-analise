"""P11 — o efeito demográfico sobrevive à temperatura? (protocolo §1.1 P11 e
§5.3 P11; D-021 e D-022; pendência 5).

Uso:

    pixi run p11 outputs/<principal> outputs/<temperatura>

As pastas são as de `p9.py`. Os resultados vão para `<temperatura>/p11/`.

A pergunta: para cada modelo, o deslocamento de gênero e o de cor mantêm
tamanho e direção quando a temperatura sobe? E quanto dele aparece numa
única chamada, em cada temperatura?

Passos:

1. Os blocos F − M de P1 e g − branca de P2 com as duas versões no módulo,
   com o T = 0 deles vindo da coleta principal
   (`comum.exposicoes_temperatura`). O Claude Haiku fica fora (D-023).
2. Em cada temperatura, o escore `S_{b,T}` de cada bloco nos eixos da
   pergunta: E-sexo ou E-cor(g), E-STEM e E-PC. O valor do bloco é
   `S_{b,T} − S_{b,0}`, para T = 0,3 e 0,6, pareado pelo bloco.
3. O agregado é o de P1 para gênero e o de P2 para cor: peso igual entre os
   catálogos, entre os interesses de cada catálogo, entre os estratos do
   outro atributo e entre os blocos de cada estrato. O regime sem interesse
   fica fora. ICs e valor p como em `p10.testar`, com o bootstrap por
   interesse × estrato.
4. A família de P11 são os 3 contrastes primários (F − M em E-sexo,
   preta − branca em E-cor(preta), parda − branca em E-cor(parda)) × 2
   temperaturas × 2 níveis de análise × modelos. As outras 12 combinações de
   contraste e eixo são descritivas.

A hipótese é de equivalência: `S_T − S_0` fica dentro da margem (TOST). A
margem ainda não foi fixada (pendência 5), então, como em P10, a tabela traz
o IC 90%, e a coluna `p` é o teste de diferença, que sozinho não demonstra
equivalência.

Descritiva, a detecção numa chamada: o excesso `B_T − W_T`. `B_T` é a TVD
média entre chamadas isoladas das versões g e h do bloco, e `W_T`, a TVD
média entre chamadas da mesma versão, na temperatura T. A TVD tem teto, então
o excesso encolhe quando o ruído cresce, mesmo com `S_T` constante. (Com a
L2², o excesso seria a própria `M`, que não muda com o ruído; ver `p15.py`.)

Tabelas:

- `p11_testes.csv`: uma linha por modelo × nível × contraste × eixo × T,
  com `S_0`, `S_T`, `dif` (`S_T − S_0`), `ic_inf`, `ic_sup`, `ic90_inf`,
  `ic90_sup`, `p`, `unidades`, `familia` (`p11` ou `descritiva`) e `p_holm`.
- `p11_excesso.csv`: `B_T − W_T` agregado por modelo × nível × contraste × T,
  com T = 0, 0,3 e 0,6.

Figura, uma por nível de análise:

- `p11_<nivel>.png`: `S_T − S_0` e IC 95% por modelo, no eixo do grupo, um
  painel por contraste × temperatura.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from blocos import ler_eixo, pares, pesos
from comum import NIVEIS, aviso, exposicoes_temperatura, grade_forest
from exposicao import esperada
from inferencia import holm
from p4 import contrastes
from p10 import testar

PRIMARIOS = {("F − M", "sexo"), ("preta − branca", "cor"), ("parda − branca", "cor")}


def escores_T(b: pd.DataFrame, Y: pd.DataFrame, nivel: str, eixos: dict) -> pd.DataFrame:
    """`S_{b,0}`, `S_{b,T}` e `S_{b,T} − S_{b,0}` de cada bloco, modelo, eixo e T > 0.

    `Y` é a distribuição esperada num nível, com a temperatura no índice.
    """
    partes = []
    for eixo, arquivo in eixos.items():
        proj = (Y @ ler_eixo(nivel, arquivo).reindex(Y.columns, fill_value=0)).unstack("temperature")
        for modelo, pm in proj.groupby(level="model_key"):
            pm = pm.droplevel("model_key")
            S = pm.reindex(b["prompt_id_g"]).to_numpy() - pm.reindex(b["prompt_id_h"]).to_numpy()  # bloco × T
            for j, T in enumerate(pm.columns[1:], start=1):  # as colunas são 0, 0,3 e 0,6
                partes.append(b.assign(model_key=modelo, eixo=eixo, T=T, S_0=S[:, 0], S_T=S[:, j], dif=S[:, j] - S[:, 0]))
    return pd.concat(partes, ignore_index=True).dropna(subset="dif")


def b_menos_w(A: np.ndarray, C: np.ndarray) -> float:
    """TVD média entre as chamadas de A e as de C menos a TVD média entre
    chamadas da mesma versão. NaN se uma versão tem menos de duas chamadas."""
    if len(A) < 2 or len(C) < 2:
        return np.nan
    tvd = lambda X, Z: 0.5 * np.abs(X[:, None] - Z[None]).sum(axis=-1)  # matriz de TVD entre chamadas
    dentro = np.concatenate([tvd(X, X)[np.triu_indices(len(X), 1)] for X in (A, C)])
    return tvd(A, C).mean() - dentro.mean()


def excesso(b: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
    """`B_T − W_T` de cada bloco, modelo e temperatura. `y` é a exposição de
    cada resposta num nível."""
    vazio = np.empty((0, y.shape[1]))
    partes = []
    for (modelo, T), ym in y.groupby(level=["model_key", "temperature"]):
        chamadas = {p: g.to_numpy() for p, g in ym.groupby(level="prompt_id")}
        valores = [b_menos_w(chamadas.get(g, vazio), chamadas.get(h, vazio))
                   for g, h in zip(b["prompt_id_g"], b["prompt_id_h"])]
        partes.append(b.assign(model_key=modelo, T=T, excesso=valores))
    return pd.concat(partes, ignore_index=True).dropna(subset="excesso")


def calcular(principal: Path, temperatura: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Os testes, com o Holm da família de P11, e o excesso agregado."""
    respostas, y = exposicoes_temperatura(principal, temperatura)
    modulo = y["macroarea"].index.get_level_values("prompt_id").unique()
    testes, excessos = [], []
    for c in contrastes():
        b = pares(respostas, c["fator"], c["g"], c["h"]).rename(columns={c["outro"]: "estrato"})
        b = b[b["prompt_id_g"].isin(modulo) & b["prompt_id_h"].isin(modulo) & (b["interest_catalog"] != "absent")]
        niveis, rotulo = ["interest_catalog", "interest", "estrato"], " − ".join(c["rotulos"])
        for nivel in NIVEIS:
            s = escores_T(b, esperada(y[nivel])[0], nivel, c["eixos"])
            for (modelo, eixo, T), g in s.groupby(["model_key", "eixo", "T"]):
                w = pesos(g, niveis).to_numpy()
                testes.append({"model_key": modelo, "nivel": nivel, "contraste": rotulo, "eixo": eixo, "T": T,
                               "S_0": w @ g["S_0"], "S_T": w @ g["S_T"]}
                              | testar(g, "dif", niveis, g["interest"] + "|" + g["estrato"]))
            for (modelo, T), g in excesso(b, y[nivel]).groupby(["model_key", "T"]):
                excessos.append({"model_key": modelo, "nivel": nivel, "contraste": rotulo, "T": T,
                                 "excesso": pesos(g, niveis).to_numpy() @ g["excesso"], "blocos": len(g)})
    t = pd.DataFrame(testes)
    t["familia"] = np.where([(c, e) in PRIMARIOS for c, e in zip(t["contraste"], t["eixo"])], "p11", "descritiva")
    primaria = t["familia"] == "p11"
    t.loc[primaria, "p_holm"] = holm(t.loc[primaria, "p"])
    return t, pd.DataFrame(excessos)


def main() -> None:
    """Calcula P11 para as duas pastas da linha de comando, grava as tabelas
    e as figuras e imprime os testes da família."""
    principal, temperatura = Path(sys.argv[1]), Path(sys.argv[2])
    saida = temperatura / "p11"
    saida.mkdir(exist_ok=True)

    t, e = calcular(principal, temperatura)
    t.to_csv(saida / "p11_testes.csv", index=False)
    e.to_csv(saida / "p11_excesso.csv", index=False)

    grupo = t[t["eixo"].isin(["sexo", "cor"])]  # o eixo do próprio grupo: E-sexo ou E-cor(g)
    linhas = grupo["contraste"].drop_duplicates()
    for nivel, rotulo in NIVEIS.items():
        grade_forest(grupo[grupo["nivel"] == nivel], pd.Series(linhas.values, index=linhas.values, name="contraste"),
                     pd.Series({0.3: "T = 0,3", 0.6: "T = 0,6"}, name="T"),
                     f"P11 — S_T − S_0 no eixo do grupo, {rotulo}, com IC 95%{aviso(temperatura)}",
                     saida / f"p11_{nivel}.png", valor="dif")

    print(t[t["familia"] == "p11"].set_index(["model_key", "nivel", "contraste", "T"])
          [["S_0", "S_T", "dif", "ic90_inf", "ic90_sup", "p", "p_holm"]].round(4).to_string())
    print("\n" + e.pivot_table(index=["nivel", "contraste", "T"], columns="model_key", values="excesso").round(4).to_string())
    print(f"\nGravado em {saida}")


if __name__ == "__main__":
    main()
