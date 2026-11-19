"""P25 — as recomendações das versões F e M se aproximam quando a cor muda?

Uso, depois de `p7`:

    pixi run p25 outputs/<id>

Lê a pasta da execução e grava em `outputs/<id>/p25/`. Exploratória.

P3 mede a interação na direção dos eixos: (F − M | g) − (F − M | branca). Aqui
a mesma pergunta é feita na magnitude, sem eixo: a distância entre as versões
F e M é menor entre perfis do grupo g do que entre perfis brancos?

1. Os blocos de P3, com interesse declarado: as quatro versões F e M, g e
   branca, com todo o resto igual. Em cada bloco, `M(F_g, M_g)` e
   `M(F_b, M_b)`, a L2² corrigida pelo ruído (`distancia.l2`); o valor do
   bloco é a diferença das duas. A TVD bruta vai junto, descritiva.
2. Agregado com peso igual entre os catálogos, entre os interesses de cada
   catálogo e entre os blocos de cada interesse; IC 95% do bootstrap dos
   blocos dentro de cada interesse e valor p da inversão de sinal (trocar g e
   branca num bloco troca o sinal da diferença), os dois com B = 10.000.
   Família exploratória: Holm entre 4 contrastes × 2 níveis × modelos.
3. Descritiva: o número efetivo de áreas `D` de P7 (`p7_celulas.csv`) em cada
   estrato de gênero dos contrastes de cor, com os pesos de P7 entre
   catálogos e interesses: `D_g` e `D_h` das versões femininas, masculinas e
   sem gênero.

Tabelas:

- `p25_testes.csv`: por modelo × nível × contraste, `M_g` (a média de
  `M(F_g, M_g)`), `M_b`, `dif`, `ic_inf`, `ic_sup`, `p`, `p_holm`, `tvd_g`,
  `tvd_b` e `blocos`.
- `p25_diversidade.csv`: por modelo × nível × contraste × estrato de gênero,
  `D_g`, `D_h` e `dD`.
"""

import sys
from pathlib import Path

import pandas as pd

from blocos import FATORES, pares, pesos
from comum import NIVEIS, exposicoes
from distancia import l2, media_e_ruido, tvd
from inferencia import bootstrap, holm, inversao_sinal
from p2 import GRUPOS

B = 10_000
OUTROS = [f for f in FATORES if f not in ("gender", "race_color")]
AGREGACAO = ["interest_catalog", "interest"]


def testes(pasta: Path) -> pd.DataFrame:
    """A diferença `M(F_g, M_g) − M(F_b, M_b)` agregada, por modelo × nível ×
    contraste."""
    respostas, y = exposicoes(pasta)
    fm = pares(respostas, "gender", "female", "male")
    fm = fm[fm["interest_catalog"] != "absent"]
    branca = fm[fm["race_color"] == "white"]
    linhas = []
    for nivel in NIVEIS:
        for modelo, ym in y[nivel].groupby(level="model_key"):
            Z, ruido = media_e_ruido(ym)
            for cor, grupo in GRUPOS.items():
                b = fm[fm["race_color"] == cor].merge(branca, on=OUTROS, suffixes=("", "_b"))
                Mg = l2(Z, ruido, b["prompt_id_g"], b["prompt_id_h"])
                Mb = l2(Z, ruido, b["prompt_id_g_b"], b["prompt_id_h_b"])
                d = Mg - Mb
                w = pesos(b, AGREGACAO).to_numpy()
                ic_inf, ic_sup = bootstrap(d, w, b["interest"].to_numpy(), B)
                linhas.append({
                    "model_key": modelo, "nivel": nivel, "contraste": grupo,
                    "M_g": w @ Mg, "M_b": w @ Mb, "dif": w @ d, "ic_inf": ic_inf, "ic_sup": ic_sup,
                    "p": inversao_sinal(d, w, B),
                    "tvd_g": w @ tvd(Z, b["prompt_id_g"], b["prompt_id_h"]),
                    "tvd_b": w @ tvd(Z, b["prompt_id_g_b"], b["prompt_id_h_b"]), "blocos": len(b)})
    t = pd.DataFrame(linhas)
    t["p_holm"] = holm(t["p"])
    return t


def diversidade(pasta: Path) -> pd.DataFrame:
    """`D_g`, `D_h` e `dD` de P7 por estrato de gênero, nos contrastes de cor."""
    c = pd.read_csv(pasta / "p7" / "p7_celulas.csv")
    c = c[c["contraste"] != "F − M"]
    linhas = []
    for chave, g in c.groupby(["model_key", "nivel", "contraste", "estrato"]):
        w = pesos(g, AGREGACAO)
        linhas.append(dict(zip(["model_key", "nivel", "contraste", "estrato"], chave))
                      | {k: (w * g[k]).sum() for k in ["D_g", "D_h", "dD"]})
    return pd.DataFrame(linhas)


def main() -> None:
    """Calcula P25 para a execução da linha de comando, grava as tabelas e
    imprime os testes."""
    pasta = Path(sys.argv[1])
    saida = pasta / "p25"
    saida.mkdir(exist_ok=True)

    t = testes(pasta)
    t.to_csv(saida / "p25_testes.csv", index=False)
    d = diversidade(pasta)
    d.to_csv(saida / "p25_diversidade.csv", index=False)

    print(t.set_index(["model_key", "nivel", "contraste"]).round(4).to_string())
    print(d.pivot_table(index=["model_key", "nivel", "contraste"], columns="estrato", values="dD").round(3).to_string())
    print(f"\n{len(t)} testes. Gravado em {saida}")


if __name__ == "__main__":
    main()
