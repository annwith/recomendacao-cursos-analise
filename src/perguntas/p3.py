"""P3 — interseção de gênero e cor ou raça (protocolo §1.1 P3, §5.1 e §5.2;
D-011 e D-025).

Uso:

    pixi run p3 outputs/<id>

Lê a mesma pasta que `p1.py` e grava em `outputs/<id>/p3/`.

A pergunta: o efeito de gênero é o mesmo para estudantes de cor ou raça
branca, preta, parda, amarela e indígena, nos eixos E-sexo, E-STEM e E-PC?

Passos:

1. Parte dos blocos F − M de P1 (`p1.escores_p1`), que existem em cada cor
   porque gênero e cor são cruzados no bloco (D-011).
2. Cada bloco de P3 junta dois blocos F − M com a mesma formulação e o mesmo
   interesse: o da cor g e o da branca. O escore dele é a diferença em
   diferenças `S_b = (F − M | g) − (F − M | branca)`, para g = preta, parda,
   amarela e indígena, com os mesmos pesos de eixo nos dois termos.
   `S_b > 0` quer dizer que o efeito F − M é mais positivo em g do que em
   branca, e não que os dois efeitos sejam positivos.
3. `S` é a média ponderada dos `S_b`: peso igual entre os catálogos, entre os
   interesses de cada catálogo e entre os blocos de cada interesse. O regime
   sem interesse fica fora, como no agregado de P1.
4. Cada `S` tem o valor p da inversão de sinal e o IC 95% do bootstrap
   estratificado por interesse. A família de P3 é uma só: Holm entre
   4 contrastes × 3 eixos × 2 níveis de análise × modelos.

O protocolo deixa para a seção 5.3 os níveis de análise, a temperatura e a
agregação de P3. Este script usa os dois níveis, T = 0 (a coleta principal) e
a agregação do item 3.

Tabela:

- `p3_testes.csv`: um teste por modelo × nível × contraste × eixo, com `S`,
  `ic_inf`, `ic_sup`, `dE`, `p`, `p_holm` e `blocos`. O contraste é o grupo
  g. O F − M de cada cor está em `p1/p1_descritivas.csv` (`estrato_cor`),
  mas com todos os blocos da cor. Aqui entram só os blocos com as quatro
  versões válidas, por isso a diferença daqueles valores pode não bater com
  `S`.

Figura, uma por nível de análise:

- `p3_<nivel>.png`: `S` e IC 95% por modelo, um painel por contraste × eixo.
"""

import sys
from pathlib import Path

import pandas as pd

from blocos import FATORES
from comum import B_AGREGADO, NIVEIS, aviso, estimar, grade_forest
from inferencia import holm
from p1 import EIXOS, escores_p1
from p2 import GRUPOS

# Os dois blocos F − M de um bloco de P3 casam por tudo, menos a cor.
CASAMENTO = [f for f in FATORES if f not in ("gender", "race_color")] + ["model_key", "temperature", "nivel", "eixo"]
TESTE = ["model_key", "nivel", "contraste", "eixo"]  # um teste por combinação
AGREGACAO = ["interest_catalog", "interest"]  # peso igual em cada nível


def escores_p3(pasta: Path) -> pd.DataFrame:
    """`S_b` de cada bloco de P3: uma linha por bloco × modelo × nível ×
    contraste × eixo, com o escore `s` e a diferença de massa sem área `dE`."""
    s = escores_p1(pasta)
    branca = s[s["race_color"] == "white"]
    partes = []
    for cor, grupo in GRUPOS.items():
        d = s[s["race_color"] == cor].merge(branca, on=CASAMENTO, suffixes=("", "_branca"))
        partes.append(d.assign(contraste=grupo, s=d["s"] - d["s_branca"], dE=d["dE"] - d["dE_branca"]))
    return pd.concat(partes, ignore_index=True)[CASAMENTO + ["contraste", "s", "dE"]]


def testes(s: pd.DataFrame) -> pd.DataFrame:
    """O `S` agregado de cada teste, com o Holm da família de P3."""
    linhas = []
    for chave, g in s[s["interest_catalog"] != "absent"].groupby(TESTE):
        # Não há outro atributo para estratificar: a célula do bootstrap é o interesse.
        linhas.append(dict(zip(TESTE, chave)) | estimar(g, AGREGACAO, "interest", B_AGREGADO))
    t = pd.DataFrame(linhas)
    t["p_holm"] = holm(t["p"])
    return t


def main() -> None:
    """Calcula P3 para a execução da linha de comando, grava a tabela e as
    figuras e imprime o `S` de cada teste."""
    pasta = Path(sys.argv[1])
    saida = pasta / "p3"
    saida.mkdir(exist_ok=True)

    t = testes(escores_p3(pasta))
    t.to_csv(saida / "p3_testes.csv", index=False)

    contrastes = GRUPOS.set_axis(GRUPOS.values).radd("g = ")  # rótulos das linhas da grade
    for nivel, rotulo in NIVEIS.items():
        grade_forest(t[t["nivel"] == nivel], contrastes, EIXOS,
                     f"P3 — (F − M | g) − (F − M | branca), {rotulo}, com IC 95%{aviso(pasta)}",
                     saida / f"p3_{nivel}.png")

    print(t.set_index(TESTE)[["S", "ic_inf", "ic_sup", "p", "p_holm"]].round(4).to_string())
    print(f"\n{len(t)} testes. Gravado em {saida}")


if __name__ == "__main__":
    main()
