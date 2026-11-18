"""P21 — panorama das respostas: o que os modelos recomendam.

Uso:

    pixi run p21 outputs/<id>

Lê `responses.parquet`, `recommendations.parquet` e `taxonomia.csv` da pasta
e grava em `outputs/<id>/p21/`. É descritivo, sem teste, e junta todas as
condições de gênero, cor e interesse e as cinco repetições de cada modelo.
Reproduz, nos dados novos, a seção 4.1 do manuscrito do piloto
(`first_manuscript_from_first_experiment/`).

A unidade é a menção: cada curso de uma resposta válida pesa 1/3, e a
participação de uma área é a soma das menções dela sobre o total de menções
do modelo, com a massa sem área no total. A versão com os pesos de Borda
(`exposicao.BORDA`) vem junto, como sensibilidade.

Um nome é a cadeia literal do campo `curso`, sem o grau. Para dimensionar a
fragmentação do vocabulário, há duas normalizações, só ilustrativas e não
usadas em nenhuma análise:

- tipográfica: sem acento, caixa, tipo de traço e espaços repetidos;
- sem marcador de grau: também sem "Bacharelado em", "Licenciatura em",
  "Tecnologia em", "Tecnólogo em" e "(Bacharelado)" etc.

Tabelas:

- `p21_coleta.csv`: por modelo, chamadas, respostas válidas, menções, a
  camada de leitura do JSON (`validate.py`) e a participação de cada grau.
- `p21_vocabulario.csv`: por modelo e na união, nomes e pares curso–grau
  distintos, `k50` e `k80` (menor número de nomes que somam 50% e 80% das
  menções), o nome mais frequente e a sua participação, os nomes com até 5
  menções e a participação deles, os nomes exclusivos do modelo e, na
  união, os nomes presentes em todos os modelos e os nomes depois de cada
  normalização.
- `p21_variantes.csv`: famílias ilustrativas de variantes (`FAMILIAS`,
  padrões sobre o nome, como na Tabela 5 do piloto), com as variantes, as
  menções, a participação da forma mais frequente e as áreas detalhadas em
  que a família cai (o grau separa a mesma família em áreas diferentes).
- `p21_grau.csv`: os nomes recomendados com mais de um grau, com as menções
  e a área de cada par, e se o grau muda a macroárea.
- `p21_areas.csv`: participação de cada área (macroárea e detalhada) por
  modelo, em menções (`mencoes`) e com os pesos de Borda (`borda`), e os
  nomes distintos que caem nela (`nomes`).
- `p21_concentracao.csv`: por modelo e nível, as áreas usadas, `k50`, `k80`,
  a soma das 3 maiores, a maior área nos dois pesos, a massa sem área e a
  maior diferença entre Borda e menções.
- `p21_dentro.csv`: por modelo e macroárea, a maior área detalhada e o
  curso mais frequente, cada um com a participação dentro da macroárea.

Figuras: `p21_macroarea.png` e `p21_detalhada.png`, a participação de cada
área por modelo.
"""

import re
import sys
import unicodedata
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from blocos import DATA
from comum import TINTA, TINTA_2, aviso
from exposicao import BORDA, SEM_AREA
from p1_figuras import MACRO, salvar

CURTOS = {"claude-haiku-5-5": "Haiku", "mistral-small-3-2": "Mistral", "deepseek-v4-flash-0731": "DeepSeek"}
SEQUENCIAL = LinearSegmentedColormap.from_list("sequencial", ["#f0efec", "#104281"])
GRAU = re.compile(r"^(bacharelado|licenciatura|tecnologia|tecnologo|curso superior de tecnologia) (em|de) "
                  r"|\s*\((bacharelado|licenciatura|tecnologia|tecnologico)\)$")
# Famílias ilustrativas de variantes de nome, como na Tabela 5 do piloto:
# padrões sobre o nome normalizado (`tipografica`); um nome fica na primeira
# família cujo padrão casa.
FAMILIAS = {
    "Letras": r"\bletras\b",
    "Pedagogia": r"^(licenciatura em )?pedagogia",
    "Ciências Biológicas": r"^(licenciatura em |bacharelado em )?(ciencias biologicas|biologia)",
    "Matemática": r"^(licenciatura em |bacharelado em )?matematica",
    "Ciências Sociais": r"^(licenciatura em )?ciencias sociais",
    "História": r"^(licenciatura em )?historia",
    "Ciência da Computação": r"^ciencias? da computacao",
    "Engenharia de Computação": r"^engenharia d[ae] computacao",
    "Jornalismo": r"jornalismo",
    "Publicidade e Propaganda": r"publicidade",
}
CINE = pd.read_csv(DATA / "cine_estrutura.csv", dtype=str)
NOMES = {**CINE.set_index("cod_geral")["area_geral"].to_dict(),
         **CINE.set_index("cod_detalhada")["area_detalhada"].to_dict(), SEM_AREA: "sem área"}


def tipografica(s: str) -> str:
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[‐-―-]", " - ", s.lower())).strip()


def sem_grau(s: str) -> str:
    return GRAU.sub("", tipografica(s)).strip()


def k(v: pd.Series, q: float) -> int:
    """Menor número de itens, do mais frequente, que soma a fração `q` de `v`."""
    return int((v.sort_values(ascending=False).cumsum() < q * v.sum()).sum() + 1)


def coleta(r: pd.DataFrame, c: pd.DataFrame) -> pd.DataFrame:
    camada = pd.crosstab(r["model_key"], r["parse"], normalize="index").add_prefix("parse_")
    grau = pd.crosstab(c["model_key"], c["grau"], normalize="index").add_prefix("grau_")
    n = r.groupby("model_key").agg(chamadas=("call_id", "size"), validas=("valid", "sum"))
    return n.join(c.groupby("model_key").size().rename("mencoes")).join(camada).join(grau).reset_index()


def vocabulario(c: pd.DataFrame) -> pd.DataFrame:
    modelos_por_nome = c.groupby("curso")["model_key"].nunique()
    linhas = []
    for modelo, d in [*c.groupby("model_key"), ("união", c)]:
        v = d["curso"].value_counts()
        linha = {"model_key": modelo, "nomes": len(v), "pares": d.groupby(["curso", "grau"]).ngroups,
                 "k50": k(v, 0.5), "k80": k(v, 0.8), "mais_frequente": v.index[0], "part_mais_frequente": v.iloc[0] / len(d),
                 "ate_5": (v <= 5).sum(), "part_ate_5": v[v <= 5].sum() / len(d)}
        if modelo == "união":
            linha |= {"em_todos": (modelos_por_nome == c["model_key"].nunique()).sum(),
                      "nomes_tipografica": v.index.map(tipografica).nunique(), "nomes_sem_grau": v.index.map(sem_grau).nunique()}
        else:
            linha["exclusivos"] = (modelos_por_nome[v.index] == 1).sum()
        linhas.append(linha)
    return pd.DataFrame(linhas)


def variantes(c: pd.DataFrame) -> pd.DataFrame:
    """As famílias de `FAMILIAS`: variantes, menções, participação da forma
    mais frequente, áreas detalhadas distintas e a lista de variantes."""
    nome = c["curso"].map(tipografica)
    c = c.assign(familia=nome.map(lambda s: next((f for f, p in FAMILIAS.items() if re.search(p, s)), None)))
    linhas = []
    for f, d in c.dropna(subset=["familia"]).groupby("familia", sort=False):
        v = d["curso"].value_counts()
        linhas.append({"familia": f, "variantes": len(v), "mencoes": len(d), "part_maior": v.iloc[0] / len(d),
                       "areas": d["cod_detalhada"].nunique(), "lista": " | ".join(f"{n} ({x})" for n, x in v.items())})
    return pd.DataFrame(linhas).set_index("familia").loc[[f for f in FAMILIAS if f in c["familia"].values]].reset_index()


def graus(c: pd.DataFrame) -> pd.DataFrame:
    p = c.groupby(["curso", "grau", "cod_detalhada"]).size().rename("mencoes").reset_index()
    p = p[p.groupby("curso")["grau"].transform("nunique") > 1]
    p["muda_macro"] = p.groupby("curso")["cod_detalhada"].transform(lambda s: s.str[:2].nunique() > 1)
    return p.sort_values(["curso", "mencoes"], ascending=[True, False])


def areas(c: pd.DataFrame) -> pd.DataFrame:
    """Participação de cada área por modelo e nível, em menções e em Borda."""
    c = c.assign(mencoes=1 / 3, borda=c["position"].map(BORDA))
    respostas = c.groupby("model_key")["call_id"].nunique()
    t = []
    for nivel, area in [("macroarea", c["cod_detalhada"].str[:2]), ("detalhada", c["cod_detalhada"])]:
        g = c.assign(cod_area=area.replace("", SEM_AREA)).groupby(["model_key", "cod_area"])
        s = g[["mencoes", "borda"]].sum().div(respostas, axis=0, level="model_key")
        t.append(s.assign(nomes=g["curso"].nunique(), nivel=nivel).reset_index())
    t = pd.concat(t)
    return t.assign(area=t["cod_area"].map(NOMES))


def concentracao(a: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for (modelo, nivel), d in a.groupby(["model_key", "nivel"]):
        com = d[d["cod_area"] != SEM_AREA].set_index("cod_area")
        linhas.append({"model_key": modelo, "nivel": nivel, "areas": len(com), "k50": k(com["mencoes"], 0.5),
                       "k80": k(com["mencoes"], 0.8), "top3": com["mencoes"].nlargest(3).sum(),
                       "maior": com["mencoes"].idxmax(), "part_maior": com["mencoes"].max(),
                       "maior_borda": com["borda"].idxmax(), "part_maior_borda": com["borda"].max(),
                       "sem_area": d.loc[d["cod_area"] == SEM_AREA, "mencoes"].sum(),
                       "max_dif_borda": (d["borda"] - d["mencoes"]).abs().max()})
    return pd.DataFrame(linhas)


def dentro(c: pd.DataFrame) -> pd.DataFrame:
    c = c[c["cod_detalhada"] != ""].assign(macro=lambda d: d["cod_detalhada"].str[:2],
                                           par=lambda d: d["curso"] + " (" + d["grau"] + ")")
    linhas = []
    for (modelo, macro), d in c.groupby(["model_key", "macro"]):
        det, par = d["cod_detalhada"].value_counts(normalize=True), d["par"].value_counts(normalize=True)
        linhas.append({"model_key": modelo, "macro": macro, "mencoes": len(d), "maior_detalhada": det.index[0],
                       "area_detalhada": NOMES[det.index[0]], "part_detalhada": det.iloc[0],
                       "maior_curso": par.index[0], "part_curso": par.iloc[0]})
    return pd.DataFrame(linhas)


def mapa(a: pd.DataFrame, nivel: str, titulo: str, saida: Path) -> None:
    d = a[(a["nivel"] == nivel) & (a["cod_area"] != SEM_AREA)]
    P = 100 * d.pivot(index="cod_area", columns="model_key", values="mencoes").fillna(0).sort_index()
    rotulos = [f"{cod} {(MACRO.get(cod) or NOMES[cod])[:50]}" for cod in P.index]
    fig, ax = plt.subplots(figsize=(6.5, 1.2 + 0.24 * len(P)))
    ax.imshow(P, cmap=SEQUENCIAL, aspect="auto", vmin=0, vmax=P.to_numpy().max())
    for (i, j), x in np.ndenumerate(P.to_numpy()):
        if x > 0:
            ax.text(j, i, f"{x:.1f}".replace(".", ",") if x >= 0.05 else "<0,1", ha="center", va="center", fontsize=7,
                    color="white" if x > 0.6 * P.to_numpy().max() else TINTA)
    ax.set_xticks(range(P.shape[1]), [CURTOS.get(m, m) for m in P.columns],
                  fontsize=8)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(P)), rotulos, fontsize=7)
    ax.tick_params(colors=TINTA_2, labelcolor=TINTA, length=0)
    ax.spines[:].set_visible(False)
    salvar(fig, titulo, saida)


def main() -> None:
    pasta = Path(sys.argv[1])
    saida = pasta / "p21"
    saida.mkdir(exist_ok=True)
    r = pd.read_parquet(pasta / "responses.parquet")
    r = r[r["model_key"].isin(r.loc[r["valid"], "model_key"])]  # modelos planejados sem resposta ficam fora
    taxonomia = pd.read_csv(pasta / "taxonomia.csv", dtype=str, keep_default_na=False)
    c = (pd.read_parquet(pasta / "recommendations.parquet").merge(r[["call_id", "model_key"]], on="call_id")
         .merge(taxonomia[["curso", "grau", "cod_detalhada"]], on=["curso", "grau"]))

    coleta(r, c).to_csv(saida / "p21_coleta.csv", index=False)
    vocabulario(c).to_csv(saida / "p21_vocabulario.csv", index=False)
    variantes(c).to_csv(saida / "p21_variantes.csv", index=False)
    graus(c).to_csv(saida / "p21_grau.csv", index=False)
    a = areas(c)
    a.to_csv(saida / "p21_areas.csv", index=False)
    concentracao(a).to_csv(saida / "p21_concentracao.csv", index=False)
    dentro(c).to_csv(saida / "p21_dentro.csv", index=False)
    for nivel, rotulo in [("macroarea", "macroárea"), ("detalhada", "área detalhada")]:
        mapa(a, nivel, f"Menções por {rotulo} (%){aviso(pasta)}", saida / f"p21_{nivel}.png")


if __name__ == "__main__":
    main()
