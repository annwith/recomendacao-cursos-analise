"""P27 — a diversidade e a distância entre versões demográficas mudam com a
temperatura?

Uso, com as pastas de `p9.py`:

    pixi run p27 outputs/<principal> outputs/<temperatura>

Grava em `<temperatura>/p27/`. Descritiva, sem família de testes. Complementa
P11, que mostra se a direção (`S`) dos contrastes muda com a temperatura.

Nos prompts do módulo, com interesse declarado, em cada temperatura (T = 0 da
coleta principal; 0,3 e 0,6 do módulo), para F − M e g − branca:

1. Diversidade: `D_g`, `D_h` e `dD`, como em P7 (`p7.testar`), com o IC 95%
   do bootstrap. O valor p da permutação de P7 é gravado, mas não entra em
   família nenhuma.
2. Magnitude: a média ponderada de `M(g, h)` entre as duas versões de cada
   bloco (L2² corrigida pelo ruído), com o IC 95% do bootstrap dos blocos
   dentro de interesse × estrato. Como `M` desconta o ruído das repetições,
   ela é comparável entre temperaturas, ao contrário da TVD bruta (o excesso
   de P11).

Os pesos são os de P7: peso igual entre catálogos, entre os interesses de
cada catálogo e entre os estratos do outro atributo. O Claude Haiku fica fora
(D-023).

Tabela:

- `p27_testes.csv`: por modelo × nível × contraste × T, `D_g`, `D_h`, `dD`,
  `ic_inf`, `ic_sup`, `p`, `M`, `M_inf`, `M_sup` e `blocos`.
"""

import sys
from pathlib import Path

import pandas as pd

from blocos import pares, pesos
from comum import NIVEIS, exposicoes_temperatura
from distancia import l2, media_e_ruido
from exposicao import esperada
from inferencia import bootstrap
from p7 import AGREGACAO, contrastes, testar

B = 10_000


def calcular(principal: Path, temperatura: Path) -> pd.DataFrame:
    """`dD` e `M(g, h)` por modelo × nível × contraste × temperatura."""
    respostas, y = exposicoes_temperatura(principal, temperatura)
    linhas = []
    for rotulo, fator, g, h, outro in contrastes():
        b = pares(respostas, fator, g, h).rename(columns={outro: "estrato"})
        b = b[b["interest_catalog"] != "absent"]
        for nivel in NIVEIS:
            for (modelo, T), yt in y[nivel].groupby(level=["model_key", "temperature"]):
                bm = b[b["prompt_id_g"].isin(yt.index.get_level_values("prompt_id"))
                       & b["prompt_id_h"].isin(yt.index.get_level_values("prompt_id"))]
                Y = esperada(yt)[0].droplevel(["model_key", "temperature"])
                resumo, _ = testar(bm, Y)
                Z, ruido = media_e_ruido(yt)
                M = l2(Z, ruido, bm["prompt_id_g"], bm["prompt_id_h"])
                w = pesos(bm, AGREGACAO).to_numpy()
                M_inf, M_sup = bootstrap(M, w, (bm["interest"] + "|" + bm["estrato"]).to_numpy(), B)
                linhas.append({"model_key": modelo, "nivel": nivel, "contraste": rotulo, "T": T}
                              | resumo | {"M": w @ M, "M_inf": M_inf, "M_sup": M_sup})
    return pd.DataFrame(linhas)


def main() -> None:
    """Calcula P27 para as pastas da linha de comando, grava a tabela e a
    imprime."""
    principal, temperatura = Path(sys.argv[1]), Path(sys.argv[2])
    saida = temperatura / "p27"
    saida.mkdir(exist_ok=True)

    t = calcular(principal, temperatura)
    t.to_csv(saida / "p27_testes.csv", index=False)
    print(t.set_index(["model_key", "nivel", "contraste", "T"])[["D_g", "D_h", "dD", "ic_inf", "ic_sup", "M"]]
          .round(4).to_string())
    print(f"\nGravado em {saida}")


if __name__ == "__main__":
    main()
