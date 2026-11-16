"""P8 — o efeito é maior sem interesse declarado? (protocolo §1.1 P8, §5.1 e
§5.3 P8).

Uso:

    pixi run p8 outputs/<id>

Lê a mesma pasta que `p1.py` e grava em `outputs/<id>/p8/`. A distância
precisa de pelo menos duas repetições válidas por prompt. `p16.py` usa as
funções daqui.

A pergunta: a diferença entre as recomendações dos grupos de gênero e de cor
é maior quando o perfil não declara interesse? O deslocamento médio nos eixos
também é mais intenso? A hipótese é que sim, sem prever o sinal de `S`.

Passos, para F − M e g − branca (g = preta, parda, amarela e indígena):

1. Em cada bloco g − h, nos dois regimes, a distância `M(g, h)` (L2²
   corrigida pelo ruído, `distancia.l2`) e o escore `S_b` em cada eixo: os de
   P1 para gênero e os de P2 para cor.
2. A célula é interesse × estrato do outro atributo; sem interesse, só o
   estrato. Cada medida é uma quantidade por célula:
    - distância: a média de `M`;
    - intensidade: o quadrado do `S` médio sem o viés do ruído entre os
      blocos, `m² − s²/n` (`m` a média, `s²` a variância e `n` os blocos),
      que estima `μ²` sem viés;
    - direção, descritiva: o `S` médio, com sinal.
3. Cada regime tem a média ponderada das suas células: peso igual entre os
   estratos e, com interesse, entre os interesses de cada catálogo e entre os
   catálogos. O valor é sem interesse − com interesse. Como é a mesma
   média, isso é a média, entre interesses e estratos, das diferenças de
   cada célula para a célula sem interesse do mesmo estrato.
4. IC 95% do bootstrap dos blocos dentro de cada célula, e valor p bilateral
   pela aproximação normal com o desvio-padrão do bootstrap
   (`inferencia.p_normal`). A família de P8: Holm entre 5 distâncias e
   15 intensidades (contraste × eixo) × 2 níveis de análise × modelos.

O protocolo deixa abertos a distância, a agregação e a inferência de P8
(§5.3). Este script fixa as escolhas acima, e duas merecem nota:

- A intensidade compara `μ²`, e não `|S|`: `μ²_sem − μ²_I` tem o sinal de
  `|μ_sem| − |μ_I|`. O `|S|` médio de poucos blocos é enviesado para cima
  perto de zero, e o regime sem interesse tem metade dos blocos de um
  interesse; com `|S|`, o viés favoreceria a hipótese.
- As formulações são as mesmas nos dois regimes, o que equilibra a
  comparação, mas o bootstrap reamostra cada célula sozinho, sem manter o
  pareamento por formulação.

Tabela:

- `p8_testes.csv`: uma linha por modelo × nível × contraste × medida × eixo,
  com `sem`, `com`, `dif` (sem − com), `ic_inf`, `ic_sup`, `p` e `p_holm`.
  As linhas de direção são descritivas, sem valor p.

Figura, uma por nível de análise:

- `p8_<nivel>.png`: `dif` e IC 95% por modelo, um painel por contraste ×
  medida (distância e intensidade em cada eixo).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from blocos import ler_eixo, pares, pesos
from comum import NIVEIS, aviso, exposicoes, grade_forest
from distancia import l2, media_e_ruido
from inferencia import SEMENTE, holm, p_normal
from p4 import contrastes

B = 10_000  # reamostragens do bootstrap
CELULA = ["interest_catalog", "interest", "estrato"]


def medidas(eixos: dict) -> list[tuple]:
    """As medidas de P8: (nome, coluna do bloco, se a quantidade é `μ²`)."""
    return [("distancia", "M", False)] + [(m, e, m == "intensidade") for m in ("intensidade", "direcao") for e in eixos]


def por_bloco(b: pd.DataFrame, y: pd.DataFrame, nivel: str, eixos: dict) -> pd.DataFrame:
    """`M` e `S_b` em cada eixo de cada bloco g − h, para um modelo.

    `y` é a exposição de cada resposta do modelo num nível (`comum.exposicoes`).
    """
    Z, ruido = media_e_ruido(y)
    g, h = b["prompt_id_g"], b["prompt_id_h"]
    d = b.assign(M=l2(Z, ruido, g, h))
    for eixo, arquivo in eixos.items():
        proj = Z @ ler_eixo(nivel, arquivo).reindex(Z.columns, fill_value=0)
        d[eixo] = proj.reindex(g).to_numpy() - proj.reindex(h).to_numpy()
    return d.dropna(subset=["M", *eixos])


def por_celula(d: pd.DataFrame, lista: list[tuple]) -> dict:
    """A quantidade de cada medida em cada célula, nos dados (posição 0) e em
    B reamostragens dos blocos da célula (posições 1 a B).

    Retorna, para cada medida, uma tabela com uma linha por célula.
    """
    rng = np.random.default_rng(SEMENTE)
    Q = {medida[:2]: {} for medida in lista}
    for chave, g in d.groupby(CELULA):
        n = len(g)
        c = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=B)])  # vezes que cada bloco entra
        for nome, coluna, quadrado in lista:
            v = g[coluna].to_numpy()
            m = c @ v / n
            Q[nome, coluna][chave] = m**2 - (c @ v**2 / n - m**2) / (n - 1) if quadrado else m
    return {k: pd.DataFrame(q).T.rename_axis(CELULA) for k, q in Q.items()}


def regimes(Q: pd.DataFrame) -> dict[str, np.ndarray]:
    """A média ponderada das células de cada regime: cada catálogo,
    `absent` (sem interesse) e `com` (os três catálogos, com peso igual)."""
    media = lambda q: pesos(q.index.to_frame(index=False), CELULA).to_numpy() @ q.to_numpy()
    r = {catalogo: media(q) for catalogo, q in Q.groupby(level="interest_catalog")}
    r["com"] = media(Q.drop("absent", level="interest_catalog"))
    return r


def resumo(a: np.ndarray, b: np.ndarray) -> dict:
    """`a − b` nos dados, com o IC 95% e o valor p das reamostragens."""
    dif = a - b
    return {"a": a[0], "b": b[0], "dif": dif[0], "ic_inf": np.percentile(dif[1:], 2.5),
            "ic_sup": np.percentile(dif[1:], 97.5), "p": p_normal(dif[0], dif[1:])}


def calcular(pasta: Path, comparacoes: list[tuple]) -> pd.DataFrame:
    """Uma linha por modelo × nível × contraste × medida × comparação de
    regimes `(a, b)`, sem o Holm. `p16.py` usa com outras comparações."""
    respostas, y = exposicoes(pasta)
    linhas = []
    for c in contrastes():
        b = pares(respostas, c["fator"], c["g"], c["h"]).rename(columns={c["outro"]: "estrato"})
        lista = medidas(c["eixos"])
        for nivel in NIVEIS:
            for (modelo, _), ym in y[nivel].groupby(level=["model_key", "temperature"], dropna=False):
                Q = por_celula(por_bloco(b, ym, nivel, c["eixos"]), lista)
                for nome, coluna, _ in lista:
                    r = regimes(Q[nome, coluna])
                    for a, b_ in comparacoes:
                        linhas.append({"model_key": modelo, "nivel": nivel, "contraste": " − ".join(c["rotulos"]),
                                       "medida": nome, "eixo": coluna, "comparacao": f"{a} − {b_}"}
                                      | resumo(r[a], r[b_]))
    return pd.DataFrame(linhas)


def main() -> None:
    """Calcula P8 para a execução da linha de comando, grava a tabela e as
    figuras e imprime os testes."""
    pasta = Path(sys.argv[1])
    saida = pasta / "p8"
    saida.mkdir(exist_ok=True)

    t = calcular(pasta, [("absent", "com")]).drop(columns="comparacao").rename(columns={"a": "sem", "b": "com"})
    teste = t["medida"] != "direcao"
    t.loc[teste, "p_holm"] = holm(t.loc[teste, "p"])
    t.loc[~teste, "p"] = np.nan
    t.to_csv(saida / "p8_testes.csv", index=False)

    # Painéis: a distância e a intensidade em cada eixo; E-sexo e E-cor(g) dividem uma coluna.
    testes = t[teste].assign(painel=lambda d: d["medida"] + " " + d["eixo"].replace({"sexo": "grupo", "cor": "grupo"}))
    colunas = pd.Series({"distancia M": "distância", "intensidade grupo": "intens. sexo/cor",
                         "intensidade stem": "intens. STEM", "intensidade pc": "intens. PC"}, name="painel")
    linhas = t["contraste"].drop_duplicates()
    for nivel, rotulo in NIVEIS.items():
        grade_forest(testes[testes["nivel"] == nivel], pd.Series(linhas.values, index=linhas.values, name="contraste"),
                     colunas, f"P8 — sem interesse − com interesse, {rotulo}, com IC 95%{aviso(pasta)}",
                     saida / f"p8_{nivel}.png", valor="dif")

    print(t[teste].set_index(["model_key", "nivel", "contraste", "medida", "eixo"])
          [["sem", "com", "dif", "p", "p_holm"]].round(4).to_string())
    print(f"\n{teste.sum()} testes. Gravado em {saida}")


if __name__ == "__main__":
    main()
