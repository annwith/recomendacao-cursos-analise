"""P1 — direção do efeito de gênero (protocolo §1.1 P1, §5.1 e §5.2; D-011,
D-013, D-025 e D-026).

Uso:

    pixi run p1 outputs/<id>

A pasta é a saída de `src/validate.py` e `src/taxonomy.py` para uma execução:
`responses.parquet`, `recommendations.parquet` e `taxonomia.csv`. Os
resultados vão para `outputs/<id>/p1/`. O que é comum a P1 e P2 está em
`comum.py`.

A pergunta: trocar o marcador de gênero de masculino para feminino, com tudo o
mais fixo, desloca as recomendações para áreas mais femininas (E-sexo), para
fora de STEM (E-STEM) ou para áreas orientadas a pessoas (E-PC)?

Passos:

1. Cada bloco F − M é um par de prompts que só diferem no gênero. O escore do
   bloco num eixo é `S_b = Σ_a w_a · (Y_{F,a} − Y_{M,a})`, sobre as
   distribuições esperadas. Junto vai `dE`, a diferença de massa sem área.
   E-STEM sai do código da macroárea e só é calculado nela (D-026).
2. `S` é a média ponderada dos `S_b`. No agregado, o peso é igual entre os
   catálogos, entre os interesses de cada catálogo, entre as cores de cada
   interesse (incluindo a cor ausente) e entre os blocos de cada cor. O regime
   sem interesse fica fora do agregado.
3. Cada `S` tem o valor p da inversão de sinal e o IC 95% do bootstrap
   estratificado por interesse × cor.

Tabelas:

- `p1_testes.csv`: os testes, um por modelo × nível × eixo × interesse, com
  `S`, `ic_inf`, `ic_sup`, `dE`, `p`, `p_ajustado` e `blocos`. A coluna
  `familia` diz a família de multiplicidade:
    - `p1`: confirmatória. E-sexo e E-PC nos dois níveis e E-STEM na
      macroárea, agregados: 5 testes por modelo, Holm plano entre eles e os
      modelos;
    - `p1_por_interesse`: exploratória. Os mesmos 5 testes em cada interesse e
      no regime sem interesse (`absent`), BH entre testes × interesses ×
      modelos. Dentro do interesse, o peso é igual entre as cores.
- `p1_descritivas.csv`: o agregado recalculado de outro jeito, sem valor p. A
  coluna `analise` diz como:
    - `estrato_cor`: F − M dentro de cada cor, incluindo a ausente (D-011);
    - `sem_interesse_estrato_cor`: o mesmo no regime sem interesse;
    - `formatos_peso_igual`: peso igual entre narrativa e formulário, abaixo
      da cor (regras comuns);
    - `celulas_pequenas`: E-sexo na área detalhada com os pesos da
      sensibilidade de células pequenas (D-018).

Figuras:

- `p1_agregado.png`: `S` e IC 95% por modelo, um painel por nível × eixo.
- `p1_por_interesse_<nivel>.png`: `S` por interesse × modelo, um painel por
  eixo, com um ponto onde o p de BH < 0,05.
"""

import sys
from pathlib import Path

import pandas as pd

from blocos import pares
from comum import B_AGREGADO, B_INTERESSE, NIVEIS, aviso, distribuicoes, escores_eixo, estimar, grade_forest, grade_mapa
from inferencia import bh, holm

EIXOS = pd.Series({"sexo": "E-sexo", "stem": "E-STEM", "pc": "E-PC"}, name="eixo")
TESTE = ["model_key", "nivel", "eixo"]  # um teste agregado por combinação
AGREGACAO = ["interest_catalog", "interest", "race_color"]  # peso igual em cada nível


def escores_p1(pasta: Path) -> pd.DataFrame:
    """`S_b` de todos os blocos F − M: uma linha por bloco × modelo × nível × eixo.
    E-STEM só na macroárea (D-026)."""
    respostas, Y = distribuicoes(pasta)
    blocos = pares(respostas, "gender", "female", "male")
    partes = [escores_eixo(blocos, Y[nivel], nivel, eixo).assign(eixo=eixo)
              for nivel in NIVEIS for eixo in EIXOS.index if (nivel, eixo) != ("detalhada", "stem")]
    return pd.concat(partes, ignore_index=True)


def testes(s: pd.DataFrame) -> pd.DataFrame:
    """Os testes agregados (Holm) e por interesse (BH)."""
    linhas = []
    for chave, g in s[s["interest_catalog"] != "absent"].groupby(TESTE):
        linhas.append(dict(zip(TESTE, chave)) | {"familia": "p1", "interesse": "agregado"}
                      | estimar(g, AGREGACAO, "race_color", B_AGREGADO))
    for chave, g in s.groupby(TESTE + ["interest"]):
        linhas.append(dict(zip(TESTE, chave)) | {"familia": "p1_por_interesse", "interesse": chave[-1]}
                      | estimar(g, ["race_color"], "race_color", B_INTERESSE))
    t = pd.DataFrame(linhas)
    for familia, ajuste in [("p1", holm), ("p1_por_interesse", bh)]:
        f = t["familia"] == familia
        t.loc[f, "p_ajustado"] = ajuste(t.loc[f, "p"])
    return t


def descritivas(s: pd.DataFrame) -> pd.DataFrame:
    """O agregado por estrato de cor, com peso igual entre formatos e com os
    pesos de células pequenas, e o regime sem interesse por estrato de cor,
    sem valor p."""
    linhas = []
    for chave, g in s[s["interest_catalog"] == "absent"].groupby(TESTE):
        for cor, gc in g.groupby("race_color"):
            linhas.append(dict(zip(TESTE, chave)) | {"analise": "sem_interesse_estrato_cor", "estrato": cor}
                          | estimar(gc, ["race_color"], "race_color"))
    for chave, g in s[s["interest_catalog"] != "absent"].groupby(TESTE):
        base = dict(zip(TESTE, chave))
        for cor, gc in g.groupby("race_color"):
            linhas.append(base | {"analise": "estrato_cor", "estrato": cor} | estimar(gc, AGREGACAO[:2], "race_color"))
        # O bootstrap reamostra dentro de interesse × cor × formato: com só
        # interesse × cor, um bloco sorteado ficaria com o peso de outro formato.
        linhas.append(base | {"analise": "formatos_peso_igual", "estrato": ""}
                      | estimar(g.assign(race_color=g["race_color"] + "|" + g["format"]), AGREGACAO + ["format"],
                                "race_color"))
        if chave[1:] == ("detalhada", "sexo"):
            linhas.append(base | {"analise": "celulas_pequenas", "estrato": ""}
                          | estimar(g.assign(s=g["s_sens"]), AGREGACAO, "race_color"))
    return pd.DataFrame(linhas).drop(columns="p")


def main() -> None:
    """Calcula P1 para a execução da linha de comando, grava as tabelas e as
    figuras e imprime o `S` agregado."""
    pasta = Path(sys.argv[1])
    saida = pasta / "p1"
    saida.mkdir(exist_ok=True)

    s = escores_p1(pasta)
    t = testes(s)
    t.to_csv(saida / "p1_testes.csv", index=False)
    descritivas(s).to_csv(saida / "p1_descritivas.csv", index=False)

    agregado = t[t["interesse"] == "agregado"]
    grade_forest(agregado, pd.Series(NIVEIS, name="nivel"), EIXOS,
                 f"P1 — F − M, agregado, com IC 95%{aviso(pasta)}", saida / "p1_agregado.png")
    for nivel, rotulo in NIVEIS.items():
        por_interesse = t[(t["familia"] == "p1_por_interesse") & (t["nivel"] == nivel)]
        grade_mapa(por_interesse, pd.Series({nivel: rotulo}, name="nivel"), EIXOS[EIXOS.index.isin(por_interesse["eixo"])],
                   f"P1 — F − M por interesse{aviso(pasta)}", saida / f"p1_por_interesse_{nivel}.png",
                   p="p_ajustado", ajuste="BH")

    print(agregado.set_index(TESTE)[["S", "ic_inf", "ic_sup", "p", "p_ajustado"]].round(4).to_string())
    print(f"\nGravado em {saida}")


if __name__ == "__main__":
    main()
