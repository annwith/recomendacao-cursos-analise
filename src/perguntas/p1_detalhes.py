"""P1 — o que está por trás do `S`: níveis, categorias, cursos e mudanças
(descritivo, sem valor p).

Uso, depois de `p1`:

    pixi run p1-detalhes outputs/<id>

O `S` de P1 é uma diferença projetada num eixo. Este script mostra as
quantidades que o leitor consegue ver diretamente, com os mesmos blocos F − M
e os mesmos pesos `ω_b` do agregado (`p1.AGREGACAO`), em quatro contextos:

- `agregado`: com interesse declarado, todas as cores (o `S` da Tabela de P1);
- `cor_ausente`: com interesse, só os perfis sem cor ou raça, em que o gênero
  é o único atributo demográfico do texto;
- `sem_interesse` e `sem_interesse_cor_ausente`: o mesmo no regime sem
  interesse, que fica fora do agregado e é uma análise à parte (Q6).

Tabelas, em `outputs/<id>/p1/detalhes/`:

- `exposicao.csv`: exposição média `F` e `M` de cada curso (par curso–grau),
  área detalhada e macroárea, a diferença `dY = F − M` e o número de blocos.
- `niveis.csv`: o nível de cada eixo em M e em F, `c + Σ_a w_a · Y_a`, com
  `c` o centro do eixo. É a média de `x_a` nas recomendações, com a massa sem
  área e sem valor contada no centro; assim, `F − M` é exatamente o `S`.
- `epc_categorias.csv`: na área detalhada, a exposição a áreas de pessoas
  (+1), mistas (0) e coisas (−1), às residuais (com o valor fracionário da
  macroárea) e à massa sem área ou sem valor. Somam 1 em cada versão.
- `cursos.csv`: `F`, `M` e `dY` de cada curso no agregado, com a área
  detalhada, a participação feminina dela no Censo e o número de blocos.
- `mudancas.csv`: quanto as recomendações mudam, sem direção. Em cada bloco,
  a distância de variação total `DVT = ½ Σ_a |Y_F,a − Y_M,a|`, com a massa
  sem área como categoria (como `distancia.tvd`), é a fração da exposição
  que troca de curso (ou de área). `tv` é a média ponderada das DVTs dos
  blocos, e não a DVT entre as distribuições médias, em que mudanças opostas
  se compensam; `mudou` é a fração ponderada de blocos com `DVT > 0`. A DVT
  é bruta: não desconta o ruído das repetições. Como as repetições variam (mesmo em
  T = 0), a régua é a mesma medida entre paráfrases do perfil (`regua` =
  `parafrase`), nos pares com o mesmo gênero (F ou M) e todo o resto igual.

Figura:

- `areas_sem_interesse.png` (`areas_maiores`): no regime sem interesse, as
  `k` áreas detalhadas com o maior `|dY|` em cada modelo, ordenadas por `dY`, com a
  exposição em M → F ao lado da barra e o número de blocos no título do
  painel. As áreas mudam de um painel para outro.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from blocos import DATA, pares, pesos
from comum import AZUL, GRADE, NIVEIS, TINTA_2, aviso, estilo, exposicoes
from exposicao import BORDA, CHAVE, esperada
from p1 import AGREGACAO
from p1_figuras import curto, n_blocos, participacao, salvar

CONTEXTOS = {
    "agregado": lambda b: b["interest_catalog"] != "absent",
    "cor_ausente": lambda b: (b["interest_catalog"] != "absent") & (b["race_color"] == "absent"),
    "sem_interesse": lambda b: b["interest_catalog"] == "absent",
    "sem_interesse_cor_ausente": lambda b: (b["interest_catalog"] == "absent") & (b["race_color"] == "absent"),
}
# Os eixos de P1 em cada nível; E-STEM só na macroárea (D-026).
EIXOS = [("detalhada", "sexo"), ("detalhada", "pc"), ("macroarea", "sexo"), ("macroarea", "stem"), ("macroarea", "pc")]
CATEGORIAS = {1.0: "pessoas", 0.0: "mista", -1.0: "coisas"}


def por_curso(pasta: Path, respostas: pd.DataFrame) -> pd.DataFrame:
    """Distribuição esperada `Y` de cada prompt sobre os pares curso–grau
    (coluna `curso|grau`), com os pesos de Borda, como `exposicao.esperada`."""
    r = pd.read_parquet(pasta / "recommendations.parquet")
    r = r.assign(area=r["curso"] + "|" + r["grau"], y=r["position"].map(BORDA))
    y = r.pivot_table(index="call_id", columns="area", values="y", aggfunc="sum", fill_value=0)
    return esperada(respostas.set_index("call_id")[CHAVE].join(y, how="inner").set_index(CHAVE, append=True))[0]


def versoes(Y: pd.DataFrame, b: pd.DataFrame, agregacao: list[str] = AGREGACAO):
    """Para cada modelo: os pesos `ω_b` do agregado (hierarquia `agregacao`)
    e as distribuições das versões `g` e `h` de cada bloco de `b`, como
    matrizes bloco × área."""
    for modelo, ym in Y.groupby(level="model_key"):
        ym = ym.droplevel(["model_key", "temperature"])
        bm = b[b["prompt_id_g"].isin(ym.index) & b["prompt_id_h"].isin(ym.index)].reset_index(drop=True)
        yield modelo, pesos(bm, agregacao).to_numpy(), ym.loc[bm["prompt_id_g"]], ym.loc[bm["prompt_id_h"]]


def comparar(Y: dict, fm: pd.DataFrame, parafrases: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`exposicao.csv` e `mudancas.csv`, para todos os contextos e níveis."""
    exposicao, mudancas = [], []
    for contexto, filtro in CONTEXTOS.items():
        for nivel, Yn in Y.items():
            for regua, b in [("F − M", fm), ("parafrase", parafrases)]:
                for modelo, w, G, H in versoes(Yn, b[filtro(b)]):
                    tv = 0.5 * np.abs(G.to_numpy() - H.to_numpy()).sum(axis=1)
                    base = {"contexto": contexto, "model_key": modelo, "nivel": nivel}
                    mudancas.append(base | {"regua": regua, "tv": w @ tv, "mudou": w @ (tv > 1e-9), "blocos": len(w)})
                    if regua == "F − M":
                        exposicao.append(pd.DataFrame(base | {"blocos": len(w), "area": G.columns, "F": w @ G.to_numpy(),
                                                              "M": w @ H.to_numpy()}))
    e = pd.concat(exposicao, ignore_index=True)
    return e.assign(dY=e["F"] - e["M"]), pd.DataFrame(mudancas)


def eixo(nivel: str, nome: str) -> pd.DataFrame:
    """As linhas de um eixo em `data/eixos_<nivel>.csv`, indexadas pela área."""
    t = pd.read_csv(DATA / f"eixos_{nivel}.csv", dtype={"cod_area": str})
    return t[t["eixo"] == nome].set_index("cod_area")


def niveis(e: pd.DataFrame) -> pd.DataFrame:
    """Nível `c + Σ_a w_a · Y_a` de cada eixo em M e em F."""
    linhas = []
    for nivel, nome in EIXOS:
        t = eixo(nivel, nome)
        c = (t["x"] - t["w"])[t["tipo"] == "propria"].iloc[0]
        d = e[e["nivel"] == nivel]
        w = d["area"].map(t["w"]).fillna(0)  # massa sem área: peso 0
        linhas.append(d[["F", "M"]].mul(w, axis=0).groupby([d["contexto"], d["model_key"]]).sum().add(c)
                      .assign(nivel=nivel, eixo=nome).reset_index())
    n = pd.concat(linhas, ignore_index=True)
    return n.assign(dif=n["F"] - n["M"])


def epc_categorias(e: pd.DataFrame) -> pd.DataFrame:
    """Exposição a cada categoria de E-PC na área detalhada, em M e em F."""
    t = eixo("detalhada", "pc")
    categoria = t["x"].map(CATEGORIAS).where(t["tipo"] == "propria", t["tipo"].replace({"sem_valor": "sem área"}))
    d = e[e["nivel"] == "detalhada"]
    d = d.assign(categoria=d["area"].map(categoria).fillna("sem área"))  # SEM_AREA não está em `t`
    c = d.groupby(["contexto", "model_key", "categoria"])[["F", "M"]].sum().reset_index()
    return c.assign(dif=c["F"] - c["M"])


def cursos(pasta: Path, e: pd.DataFrame) -> pd.DataFrame:
    """`F`, `M` e `dY` de cada curso no agregado, com a área detalhada e a
    participação feminina dela."""
    taxonomia = pd.read_csv(pasta / "taxonomia.csv", dtype=str, keep_default_na=False)
    taxonomia = taxonomia.set_index(taxonomia["curso"] + "|" + taxonomia["grau"])["cod_detalhada"]
    sexo = eixo("detalhada", "sexo")
    c = e[(e["nivel"] == "curso") & (e["contexto"] == "agregado")].drop(columns=["contexto", "nivel"])
    c[["curso", "grau"]] = c.pop("area").str.split("|", expand=True)
    c["cod_detalhada"] = (c["curso"] + "|" + c["grau"]).map(taxonomia)
    return c.join(sexo[["area", "x"]], on="cod_detalhada").rename(columns={"x": "participacao_feminina"})


def areas_maiores(d: pd.DataFrame, nomes: pd.DataFrame, h: str, g: str, sufixo, xlabel: str, titulo: str,
                  saida: Path, k: int = 10) -> None:
    """`dY` nas `k` áreas detalhadas de maior `|dY|`, um painel por modelo,
    com a exposição em `h` → `g` ao lado da barra e o número de blocos no
    título do painel. As áreas mudam de um painel para outro.

    `d` tem uma linha por modelo × área, com `dY`, `blocos` e as exposições
    nas colunas `h` e `g`; `nomes`, o nome (`area`) e o valor `x` do eixo de
    cada área com valor; `sufixo(x)` é o texto entre parênteses no rótulo.
    """
    d = d[d["area"].isin(nomes.index)]
    modelos = sorted(d["model_key"].unique())
    limite = 100 * d["dY"].abs().max() * 1.45  # folga para o texto h → g
    fig, ax = plt.subplots(len(modelos), 1, figsize=(10, 0.8 + 0.32 * k * len(modelos)), sharex=True)
    for a, modelo in zip(ax, modelos):
        m = d[d["model_key"] == modelo]
        m = m.loc[m["dY"].abs().nlargest(k).index].sort_values("dY")
        y = np.arange(len(m))
        a.grid(axis="x", color=GRADE, lw=0.8)
        a.axvline(0, color=TINTA_2, lw=1)
        a.set_axisbelow(True)  # a grade fica atrás das barras
        a.barh(y, 100 * m["dY"], height=0.6, color=AZUL)
        for yi, (_, r) in zip(y, m.iterrows()):
            fora = 100 * r["dY"] + (1 if r["dY"] > 0 else -1)
            a.text(fora, yi, f"{100 * r[h]:.0f}% → {100 * r[g]:.0f}%", va="center", fontsize=7,
                   color=TINTA_2, ha="left" if r["dY"] > 0 else "right")
        a.set_yticks(y, [f"{curto(nomes.loc[c, 'area'], 56)} ({sufixo(nomes.loc[c, 'x'])})" for c in m["area"]],
                     fontsize=8)
        a.set_xlim(-limite, limite)
        estilo(a, f"{modelo} · {n_blocos(m['blocos'])}")
    ax[-1].set_xlabel(xlabel, color=TINTA_2)
    salvar(fig, titulo, saida)


def main() -> None:
    """Grava as tabelas e imprime os níveis no agregado."""
    pasta = Path(sys.argv[1])
    saida = pasta / "p1" / "detalhes"
    saida.mkdir(exist_ok=True)

    respostas, y = exposicoes(pasta)
    Y = {"curso": por_curso(pasta, respostas)} | {nivel: esperada(y[nivel])[0] for nivel in NIVEIS}
    fm = pares(respostas, "gender", "female", "male")
    parafrases = pd.concat([pares(respostas, "profile_paraphrase", a, b)
                            for a, b in [("p1", "p2"), ("p1", "p3"), ("p2", "p3")]])
    parafrases = parafrases[parafrases["gender"].isin(["female", "male"])]

    e, mudancas = comparar(Y, fm, parafrases)
    n = niveis(e)
    e.to_csv(saida / "exposicao.csv", index=False)
    mudancas.to_csv(saida / "mudancas.csv", index=False)
    n.to_csv(saida / "niveis.csv", index=False)
    epc_categorias(e).to_csv(saida / "epc_categorias.csv", index=False)
    cursos(pasta, e).to_csv(saida / "cursos.csv", index=False)
    areas_maiores(e[(e["contexto"] == "sem_interesse") & (e["nivel"] == "detalhada")], participacao("detalhada"),
                  "M", "F", lambda x: f"{100 * x:.0f}% F", "ΔY, F − M (p.p. de exposição); ao lado: exposição em M → F",
                  f"P1 — Sem interesse: áreas detalhadas com as maiores diferenças, F − M{aviso(pasta)}",
                  saida / "areas_sem_interesse.png")

    print((100 * n[n["contexto"] == "agregado"].set_index(["model_key", "nivel", "eixo"])[["M", "F", "dif"]])
          .round(1).to_string())
    print(f"\nGravado em {saida}")


if __name__ == "__main__":
    main()
