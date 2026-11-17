"""P2 — direção do efeito de cor ou raça (protocolo §1.1 P2, §5.1 e §5.2;
D-019, D-024, D-025, D-026 e D-027).

Uso:

    pixi run p2 outputs/<id>

Lê a mesma pasta que `p1.py` e grava em `outputs/<id>/p2/`. O que é comum a
P1 e P2 está em `comum.py`.

A pergunta: trocar a cor ou raça de branca para preta, parda, amarela ou
indígena, com tudo o mais fixo, desloca as recomendações? Para onde: para
áreas em que o grupo tem maior participação em relação aos brancos
(E-cor(g)), para dentro ou para fora de STEM (E-STEM) e para pessoas ou coisas
(E-PC)?

Passos, os mesmos de P1 com a cor no lugar do gênero:

1. Cada bloco g − branca é um par de prompts que só diferem na cor. O escore
   do bloco num eixo é `S_b = Σ_a w_a · (Y_{g,a} − Y_{branca,a})`. Cada
   contraste usa o eixo de cor do próprio grupo: preta − branca usa
   E-cor(preta), e assim por diante. Nas tabelas, esse eixo aparece como
   `cor`. E-STEM sai do código da macroárea e só é calculado nela, como em
   P1 (D-026).
2. `S` é a média ponderada dos `S_b`. No agregado, o peso é igual entre os
   catálogos, entre os interesses de cada catálogo, entre os gêneros de cada
   interesse (F, M e ausente; D-024) e entre os blocos de cada gênero. O
   regime sem interesse fica fora do agregado.
3. Cada `S` tem o valor p da inversão de sinal e o IC 95% do bootstrap
   estratificado por interesse × gênero.
4. Em E-cor(g), `S_rel = S / c` divide o `S` pelo centro `c` do eixo, a
   participação típica do grupo nas áreas (D-027): `S_rel = 0,02` quer dizer
   participação de g 2% maior nas áreas recomendadas à versão g. Como `c` é
   constante, o IC muda de escala e o p não muda. `S_rel` permite comparar os
   quatro grupos; `S`, o tamanho do deslocamento em p.p.

Tabelas:

- `p2_testes.csv`: os testes, um por modelo × nível × contraste × eixo ×
  interesse, com as colunas de `p1_testes.csv` e, em E-cor(g), `centro`,
  `S_rel`, `ic_inf_rel` e `ic_sup_rel`. São 18 testes por modelo (D-027):
  4 contrastes × (E-cor(g) e E-PC nos dois níveis + E-STEM na macroárea),
  menos amarela e indígena em E-cor(g) na área detalhada, que ficam
  descritivos. As famílias:
    - `p2`: a análise agregada prevista no protocolo, que a especificava
      como confirmatória; como os modelos e o N não foram fixados para isso,
      o estudo a trata como exploratória. Os 18 testes agregados, Holm plano
      entre eles e os modelos. Preta − branca e parda − branca em E-cor(g)
      eram os testes primários, sem prioridade de α dentro da família;
    - `p2_por_interesse`: exploratória. Os 18 testes em cada interesse e no
      regime sem interesse (`absent`), BH entre testes × interesses ×
      modelos. Dentro do interesse, o peso é igual entre os gêneros.
- `p2_descritivas.csv`: sem valor p, com `S_rel` em E-cor(g). A coluna
  `analise` diz o quê:
    - `agregado`: amarela e indígena em E-cor(g) na área detalhada, com a
      agregação do item 2 (D-027). Nesse nível, 11 e 30 das 95 áreas têm
      menos de 100 formados do grupo;
    - `estrato_genero`: g − branca dentro de cada gênero, incluindo o ausente
      (D-024);
    - `formatos_peso_igual`: peso igual entre narrativa e formulário, abaixo
      do gênero (regras comuns);
    - `celulas_pequenas`: E-cor(g) na área detalhada com os pesos da
      sensibilidade de células pequenas (D-018);
    - `sem_interesse`: o regime sem interesse, com peso igual entre os
      gêneros; `sem_interesse_estrato_genero`: o mesmo dentro de cada gênero;
    - `por_interesse`: amarela e indígena em E-cor(g) na área detalhada em
      cada interesse (na coluna `estrato`), como em `p2_por_interesse`;
    - `e_part`: cada uma das cinco cores contra a média das outras quatro, no
      eixo E-part(g) (D-019). Como `S` é linear, é a média dos quatro
      contrastes g − h no mesmo eixo, com a agregação do item 2. Sem IC.

Figuras, uma por nível de análise:

- `p2_agregado_<nivel>.png`: `S` e IC 95% por modelo, um painel por
  contraste × eixo, com `S_rel` nos painéis de E-cor(g).
- `p2_por_interesse_<nivel>.png`: `S` por interesse × modelo, um painel por
  contraste × eixo, com `S_rel` em E-cor(g) e um ponto onde o p de BH < 0,05.
"""

import sys
from pathlib import Path

import pandas as pd

from blocos import DATA, pares, pesos
from comum import B_AGREGADO, B_INTERESSE, NIVEIS, aviso, distribuicoes, escores_eixo, estimar, grade_forest, grade_mapa
from inferencia import bh, holm

# Valor de `race_color` nos prompts → nome do grupo nos eixos e nas tabelas.
GRUPOS = pd.Series({"black": "preta", "brown": "parda", "yellow": "amarela", "indigenous": "indigena"},
                   name="contraste")
CORES = {"white": "branca"} | GRUPOS.to_dict()
EIXOS = pd.Series({"cor": "E-cor(g)", "stem": "E-STEM", "pc": "E-PC"}, name="eixo")
TESTE = ["model_key", "nivel", "contraste", "eixo"]  # um teste agregado por combinação
AGREGACAO = ["interest_catalog", "interest", "gender"]  # peso igual em cada nível
# (nível, contraste, eixo) descritivos: E-cor(g) com células pequenas demais (D-027).
DESCRITIVOS = [("detalhada", "amarela", "cor"), ("detalhada", "indigena", "cor")]


def escores_p2(respostas: pd.DataFrame, Y: dict) -> pd.DataFrame:
    """`S_b` de todos os blocos g − branca: uma linha por bloco × modelo ×
    nível × contraste × eixo. E-STEM só na macroárea (D-026)."""
    partes = []
    for cor, grupo in GRUPOS.items():
        blocos = pares(respostas, "race_color", cor, "white")
        for nivel in NIVEIS:
            for eixo in EIXOS.index.drop("stem") if nivel == "detalhada" else EIXOS.index:
                arquivo = f"cor_{grupo}" if eixo == "cor" else eixo
                partes.append(escores_eixo(blocos, Y[nivel], nivel, arquivo).assign(contraste=grupo, eixo=eixo))
    return pd.concat(partes, ignore_index=True)


def testes(s: pd.DataFrame) -> pd.DataFrame:
    """Os testes agregados (Holm na família `p2`) e por interesse (BH)."""
    s = s[~pd.MultiIndex.from_frame(s[["nivel", "contraste", "eixo"]]).isin(DESCRITIVOS)]
    linhas = []
    for chave, g in s[s["interest_catalog"] != "absent"].groupby(TESTE):
        linhas.append(dict(zip(TESTE, chave)) | {"familia": "p2", "interesse": "agregado"}
                      | estimar(g, AGREGACAO, "gender", B_AGREGADO))
    for chave, g in s.groupby(TESTE + ["interest"]):
        linhas.append(dict(zip(TESTE, chave)) | {"familia": "p2_por_interesse", "interesse": chave[-1]}
                      | estimar(g, ["gender"], "gender", B_INTERESSE))
    t = pd.DataFrame(linhas)
    for familia, ajuste in [("p2", holm), ("p2_por_interesse", bh)]:
        f = t["familia"] == familia
        t.loc[f, "p_ajustado"] = ajuste(t.loc[f, "p"])
    return relativo(t)


def descritivas(s: pd.DataFrame) -> pd.DataFrame:
    """O agregado dos testes descritivos, por estrato de gênero, com peso igual
    entre formatos e com os pesos de células pequenas, o regime sem interesse
    (todo e por estrato de gênero) e os testes descritivos por interesse, sem
    valor p."""
    linhas = []
    for chave, g in s[s["interest_catalog"] == "absent"].groupby(TESTE):
        base = dict(zip(TESTE, chave))
        linhas.append(base | {"analise": "sem_interesse", "estrato": ""} | estimar(g, ["gender"], "gender"))
        for genero, gg in g.groupby("gender"):
            linhas.append(base | {"analise": "sem_interesse_estrato_genero", "estrato": genero}
                          | estimar(gg, ["gender"], "gender"))
    descritivos = s[pd.MultiIndex.from_frame(s[["nivel", "contraste", "eixo"]]).isin(DESCRITIVOS)]
    for chave, g in descritivos.groupby(TESTE + ["interest"]):
        linhas.append(dict(zip(TESTE, chave)) | {"analise": "por_interesse", "estrato": chave[-1]}
                      | estimar(g, ["gender"], "gender"))
    for chave, g in s[s["interest_catalog"] != "absent"].groupby(TESTE):
        base = dict(zip(TESTE, chave))
        if chave[1:] in DESCRITIVOS:
            linhas.append(base | {"analise": "agregado", "estrato": ""} | estimar(g, AGREGACAO, "gender"))
        for genero, gg in g.groupby("gender"):
            linhas.append(base | {"analise": "estrato_genero", "estrato": genero} | estimar(gg, AGREGACAO[:2], "gender"))
        # O bootstrap reamostra dentro de interesse × gênero × formato: com só
        # interesse × gênero, um bloco sorteado ficaria com o peso de outro formato.
        linhas.append(base | {"analise": "formatos_peso_igual", "estrato": ""}
                      | estimar(g.assign(gender=g["gender"] + "|" + g["format"]), AGREGACAO + ["format"], "gender"))
        if chave[1] == "detalhada" and chave[3] == "cor":
            linhas.append(base | {"analise": "celulas_pequenas", "estrato": ""}
                          | estimar(g.assign(s=g["s_sens"]), AGREGACAO, "gender"))
    return relativo(pd.DataFrame(linhas).drop(columns="p"))


def centros() -> pd.DataFrame:
    """O centro `c` de E-cor(g), uma linha por nível × contraste, com
    `eixo = "cor"`."""
    linhas = []
    for nivel in NIVEIS:
        e = pd.read_csv(DATA / f"eixos_{nivel}.csv")
        e = e[e["tipo"] != "sem_valor"]
        for grupo in GRUPOS:
            c = e[e["eixo"] == f"cor_{grupo}"]
            linhas.append({"nivel": nivel, "contraste": grupo, "eixo": "cor", "centro": (c["x"] - c["w"]).iloc[0]})
    return pd.DataFrame(linhas)


def relativo(t: pd.DataFrame) -> pd.DataFrame:
    """Acrescenta `centro` e `S_rel`, `ic_inf_rel` e `ic_sup_rel`, o `S` e o
    IC divididos pelo centro do eixo, nas linhas de E-cor(g) (D-027)."""
    t = t.merge(centros(), how="left")
    t[["S_rel", "ic_inf_rel", "ic_sup_rel"]] = t[["S", "ic_inf", "ic_sup"]].div(t["centro"], axis=0)
    return t


def para_figura(t: pd.DataFrame) -> pd.DataFrame:
    """`S`, `ic_inf` e `ic_sup` trocados pelos relativos em E-cor(g)."""
    cor = t["eixo"] == "cor"
    t = t.copy()
    t.loc[cor, ["S", "ic_inf", "ic_sup"]] = t.loc[cor, ["S_rel", "ic_inf_rel", "ic_sup_rel"]].to_numpy()
    return t


def e_part(respostas: pd.DataFrame, Y: dict) -> pd.DataFrame:
    """Cada cor g contra a média das outras quatro, no eixo E-part(g) (D-019).

    Calcula o `S` agregado de cada contraste g − h no eixo E-part(g) e tira a
    média dos quatro valores de h.
    """
    linhas = []
    for g, grupo in CORES.items():
        for h in CORES.keys() - {g}:
            blocos = pares(respostas, "race_color", g, h)
            for nivel in NIVEIS:
                s = escores_eixo(blocos, Y[nivel], nivel, f"part_{grupo}")
                for modelo, sm in s[s["interest_catalog"] != "absent"].groupby("model_key"):
                    w = pesos(sm, AGREGACAO)
                    linhas.append({"model_key": modelo, "nivel": nivel, "contraste": grupo,
                                   "S": (w * sm["s"]).sum(), "dE": (w * sm["dE"]).sum()})
    media = pd.DataFrame(linhas).groupby(["model_key", "nivel", "contraste"], as_index=False).mean()
    return media.assign(eixo="part", analise="e_part", estrato="")


def main() -> None:
    """Calcula P2 para a execução da linha de comando, grava as tabelas e as
    figuras e imprime o `S` agregado."""
    pasta = Path(sys.argv[1])
    saida = pasta / "p2"
    saida.mkdir(exist_ok=True)

    respostas, Y = distribuicoes(pasta)
    s = escores_p2(respostas, Y)
    t = testes(s)
    t.to_csv(saida / "p2_testes.csv", index=False)
    pd.concat([descritivas(s), e_part(respostas, Y)]).to_csv(saida / "p2_descritivas.csv", index=False)

    contrastes = GRUPOS.set_axis(GRUPOS.values) + " − branca"  # rótulos das linhas da grade
    figura = para_figura(t)
    for nivel, rotulo in NIVEIS.items():
        d = figura[figura["nivel"] == nivel]
        eixos = EIXOS[EIXOS.index.isin(d["eixo"])].replace({"E-cor(g)": "E-cor(g), S/c"})
        grade_forest(d[d["interesse"] == "agregado"], contrastes, eixos,
                     f"P2 — g − branca, agregado, {rotulo}, com IC 95%{aviso(pasta)}",
                     saida / f"p2_agregado_{nivel}.png")
        grade_mapa(d[d["familia"] == "p2_por_interesse"], contrastes, eixos,
                   f"P2 — g − branca por interesse, {rotulo}{aviso(pasta)}", saida / f"p2_por_interesse_{nivel}.png",
                   p="p_ajustado", ajuste="BH")

    agregado = t[t["interesse"] == "agregado"].set_index(TESTE)
    print(agregado[["S", "S_rel", "ic_inf", "ic_sup", "p", "p_ajustado"]].round(4).to_string())
    print(f"\nGravado em {saida}")


if __name__ == "__main__":
    main()
