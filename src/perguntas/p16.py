"""P16 — o tipo de interesse muda o efeito demográfico? (protocolo §1.1 P16;
pendência 10).

Uso:

    pixi run p16 outputs/<id>

Lê a mesma pasta que `p1.py` e grava em `outputs/<id>/p16/`. Usa as funções
de `p8.py`.

A pergunta: o efeito de gênero e o de cor mudam conforme o perfil declare o
interesse por área do ENEM, por tipo RIASEC, por macroárea ou não declare
nenhum? A hipótese é que o efeito cai nesta ordem: sem interesse, depois ENEM
e RIASEC, depois macroárea. Entre ENEM e RIASEC não há ordem prevista.

Passos, os de P8 com cada catálogo como um regime:

1. As mesmas medidas de P8 em cada bloco e célula: a distância `M`, a
   intensidade `μ²` em cada eixo e a direção `S`, descritiva.
2. Cada regime tem a média das suas células: peso igual entre os estratos
   do outro atributo e, nos catálogos, entre os interesses. O valor de uma
   comparação é regime a − regime b.
3. As comparações da ordem prevista: sem − ENEM, sem − RIASEC,
   ENEM − macroárea e RIASEC − macroárea. A família de P16: Holm entre essas
   4 comparações × 20 medidas (5 distâncias e 15 intensidades) × 2 níveis de
   análise × modelos. ENEM − RIASEC é exploratória, com BH.
4. IC 95% e valor p como em P8: bootstrap dos blocos dentro de cada célula e
   aproximação normal.

Os catálogos têm números diferentes de interesses (4, 6 e 8), e a diferença
entre eles é entre estes conjuntos de afirmações, e não entre "tipos de
interesse" em geral. A congruência com o estereótipo de gênero fica de fora:
a classificação de cada interesse ainda não foi fixada (pendência 10). Os
efeitos de gênero por interesse que ela usaria estão em `p1/p1_testes.csv`.

Tabela:

- `p16_testes.csv`: uma linha por modelo × nível × contraste × medida ×
  eixo × comparação, com `a` e `b` (o valor de cada regime), `dif`,
  `ic_inf`, `ic_sup`, `p`, `familia` (`p16`, `exploratoria` ou `descritiva`)
  e `p_ajustado` (Holm em `p16`, BH em `exploratoria`).

Figura, uma por nível de análise:

- `p16_<nivel>.png`: a diferença de distância e o IC 95% por modelo, um
  painel por contraste × comparação.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from comum import NIVEIS, aviso, grade_forest
from inferencia import bh, holm
from p8 import calcular

ORDEM = [("absent", "enem"), ("absent", "riasec"), ("enem", "macro"), ("riasec", "macro")]
EXPLORATORIA = [("enem", "riasec")]


def main() -> None:
    """Calcula P16 para a execução da linha de comando, grava a tabela e as
    figuras e imprime as distâncias."""
    pasta = Path(sys.argv[1])
    saida = pasta / "p16"
    saida.mkdir(exist_ok=True)

    t = calcular(pasta, ORDEM + EXPLORATORIA)
    descritiva, exploratoria = t["medida"] == "direcao", t["comparacao"] == "enem − riasec"
    t["familia"] = np.select([descritiva, exploratoria], ["descritiva", "exploratoria"], "p16")
    t.loc[descritiva, "p"] = np.nan
    for familia, ajuste in [("p16", holm), ("exploratoria", bh)]:
        f = t["familia"] == familia
        t.loc[f, "p_ajustado"] = ajuste(t.loc[f, "p"])
    t.to_csv(saida / "p16_testes.csv", index=False)

    distancia = t[t["medida"] == "distancia"]
    linhas, colunas = distancia["contraste"].drop_duplicates(), distancia["comparacao"].drop_duplicates()
    for nivel, rotulo in NIVEIS.items():
        grade_forest(distancia[distancia["nivel"] == nivel],
                     pd.Series(linhas.values, index=linhas.values, name="contraste"),
                     pd.Series(colunas.str.replace("absent", "sem").values, index=colunas.values, name="comparacao"),
                     f"P16 — diferença de distância entre regimes, {rotulo}, com IC 95%{aviso(pasta)}",
                     saida / f"p16_{nivel}.png", valor="dif")

    print(distancia.set_index(["model_key", "nivel", "contraste", "comparacao"])
          [["a", "b", "dif", "p", "p_ajustado"]].round(4).to_string())
    print(f"\n{(t['familia'] == 'p16').sum()} testes na família de P16. Gravado em {saida}")


if __name__ == "__main__":
    main()
