"""P2 — o que está por trás do `S`: níveis, áreas e quanto as recomendações
mudam (descritivo, sem valor p).

Uso, depois de `p2`:

    pixi run p2-detalhes outputs/<id>

É o `p1_detalhes.py` de P2: os mesmos blocos g − branca e os mesmos pesos
`ω_b` do agregado (`p2.AGREGACAO`), em quatro contextos:

- `agregado`: com interesse declarado, os três gêneros (o `S` da Tabela de P2);
- `genero_ausente`: com interesse, só os perfis sem gênero, em que a cor ou
  raça é o único atributo demográfico do texto;
- `sem_interesse` e `sem_interesse_genero_ausente`: o mesmo no regime sem
  interesse, que fica fora do agregado e é uma análise à parte (Q6).

Tabelas, em `outputs/<id>/p2/detalhes/`:

- `niveis.csv`: o nível de cada eixo na versão branca e na versão g,
  `c + Σ_a w_a · Y_a`, com `c` o centro do eixo; `dif = g − branca` é
  exatamente o `S`. Em E-cor(g), o eixo é o do próprio grupo, e o nível é a
  participação média de g (entre g e brancos) nas áreas recomendadas, com a
  massa sem área contada no centro.
- `exposicao.csv`: exposição média `g` e `branca` de cada área detalhada e
  macroárea, `dY = g − branca` e o número de blocos.
- `mudancas.csv`: quanto as recomendações mudam, sem direção, como em
  `p1_detalhes.py`: `tv` é a DVT média ponderada dos blocos e `mudou`, a
  fração ponderada de blocos com DVT > 0, em cursos, áreas detalhadas e
  macroáreas. A régua (`regua` = `parafrase`) é a mesma medida entre duas
  paráfrases do perfil com a mesma cor, branca ou g, e todo o resto igual.
  A DVT é bruta: inclui o ruído das repetições.
- `mudancas_por_interesse.csv`: o mesmo em cada interesse (incluindo o
  regime sem interesse, `absent`), com peso igual entre os gêneros.

Figuras (descritivas):

- `areas_sem_interesse_<grupo>.png`: no regime sem interesse, as `k` áreas
  detalhadas com o maior `|dY|` em cada modelo, com a exposição em
  branca → g ao lado da barra e, entre parênteses, E-cor(g) da área
  (`p1_detalhes.areas_maiores`). As áreas são escolhidas pelo tamanho da
  diferença observada.
- `dvt_por_interesse.png`: em áreas detalhadas, a DVT de g − branca menos a
  da paráfrase, por interesse × modelo, um painel por contraste, com as duas
  DVTs escritas na célula.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from blocos import pares
from comum import DIVERGENTE, NIVEIS, TINTA, aviso, estilo, exposicoes
from exposicao import esperada
from p1_detalhes import areas_maiores, eixo, por_curso, versoes
from p1_figuras import INTERESSES, salvar
from p2 import AGREGACAO, GRUPOS
from p2_figuras import NOME, participacao

CONTEXTOS = {
    "agregado": lambda b: b["interest_catalog"] != "absent",
    "genero_ausente": lambda b: (b["interest_catalog"] != "absent") & (b["gender"] == "absent"),
    "sem_interesse": lambda b: b["interest_catalog"] == "absent",
    "sem_interesse_genero_ausente": lambda b: (b["interest_catalog"] == "absent") & (b["gender"] == "absent"),
}
# Os eixos de P2 em cada nível; E-STEM só na macroárea (D-026).
EIXOS = [("detalhada", "cor"), ("detalhada", "pc"), ("macroarea", "cor"), ("macroarea", "stem"), ("macroarea", "pc")]


def blocos(respostas: pd.DataFrame) -> dict:
    """Para cada contraste, os blocos g − branca e os pares de paráfrases com
    a mesma cor, branca ou g (a régua)."""
    parafrases = pd.concat([pares(respostas, "profile_paraphrase", a, b)
                            for a, b in [("p1", "p2"), ("p1", "p3"), ("p2", "p3")]])
    return {grupo: {"g − branca": pares(respostas, "race_color", cor, "white"),
                    "parafrase": parafrases[parafrases["race_color"].isin([cor, "white"])]}
            for cor, grupo in GRUPOS.items()}


def dvt(Yn: pd.DataFrame, b: pd.DataFrame, agregacao: list[str], base: dict) -> list[dict]:
    """DVT média ponderada e fração de blocos com mudança, por modelo."""
    linhas = []
    for modelo, w, G, H in versoes(Yn, b, agregacao):
        tv = 0.5 * np.abs(G.to_numpy() - H.to_numpy()).sum(axis=1)
        linhas.append(base | {"model_key": modelo, "tv": w @ tv, "mudou": w @ (tv > 1e-9), "blocos": len(w)})
    return linhas


def comparar(Y: dict, todos: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`exposicao.csv` e `mudancas.csv`, para todos os contextos e níveis."""
    exposicao, mudancas = [], []
    for grupo, b in todos.items():
        for contexto, filtro in CONTEXTOS.items():
            for nivel, Yn in Y.items():
                base = {"contexto": contexto, "nivel": nivel, "contraste": grupo}
                for regua, br in b.items():
                    mudancas += dvt(Yn, br[filtro(br)], AGREGACAO, base | {"regua": regua})
                if nivel == "curso":
                    continue
                gb = b["g − branca"]
                for modelo, w, G, H in versoes(Yn, gb[filtro(gb)], AGREGACAO):
                    exposicao.append(pd.DataFrame(base | {"model_key": modelo, "blocos": len(w), "area": G.columns,
                                                          "g": w @ G.to_numpy(), "branca": w @ H.to_numpy()}))
    e = pd.concat(exposicao, ignore_index=True)
    return e.assign(dY=e["g"] - e["branca"]), pd.DataFrame(mudancas)


def por_interesse(Y: dict, todos: dict) -> pd.DataFrame:
    """`mudancas_por_interesse.csv`: a DVT em cada interesse, com peso igual
    entre os gêneros."""
    linhas = []
    for grupo, b in todos.items():
        for regua, br in b.items():
            for interesse, bi in br.groupby("interest"):
                for nivel, Yn in Y.items():
                    base = {"contraste": grupo, "interesse": interesse, "nivel": nivel, "regua": regua}
                    linhas += dvt(Yn, bi, ["gender"], base)
    return pd.DataFrame(linhas)


def niveis(e: pd.DataFrame) -> pd.DataFrame:
    """Nível `c + Σ_a w_a · Y_a` de cada eixo em branca e em g."""
    linhas = []
    for nivel, nome in EIXOS:
        for grupo in GRUPOS:
            t = eixo(nivel, f"cor_{grupo}" if nome == "cor" else nome)
            c = (t["x"] - t["w"])[t["tipo"] == "propria"].iloc[0]
            d = e[(e["nivel"] == nivel) & (e["contraste"] == grupo)]
            w = d["area"].map(t["w"]).fillna(0)  # massa sem área: peso 0
            linhas.append(d[["branca", "g"]].mul(w, axis=0).groupby([d["contexto"], d["model_key"]]).sum().add(c)
                          .assign(nivel=nivel, contraste=grupo, eixo=nome, centro=c).reset_index())
    n = pd.concat(linhas, ignore_index=True)
    return n.assign(dif=n["g"] - n["branca"])


def figura_dvt(m: pd.DataFrame, titulo: str, saida: Path) -> None:
    """DVT de g − branca menos a da paráfrase em áreas detalhadas, por
    interesse × modelo, um painel por contraste; na célula, as duas DVTs."""
    m = m[m["nivel"] == "detalhada"].pivot_table(index=["contraste", "interesse", "model_key"], columns="regua",
                                                  values="tv")
    excesso = 100 * (m["g − branca"] - m["parafrase"])
    limite = excesso.abs().max()
    linhas = list(INTERESSES)
    fig, ax = plt.subplots(1, len(GRUPOS), figsize=(19, 8), sharey=True)
    for a, grupo in zip(ax, GRUPOS):
        E = excesso.loc[grupo].unstack("model_key").loc[linhas]
        im = a.imshow(E, cmap=DIVERGENTE, vmin=-limite, vmax=limite, aspect="auto")
        for (i, j), _ in np.ndenumerate(E.to_numpy()):
            r = m.loc[(grupo, linhas[i], E.columns[j])]
            a.text(j, i, f"{100 * r['g − branca']:.0f}/{100 * r['parafrase']:.0f}", ha="center", va="center",
                   fontsize=7, color=TINTA)
        for fronteira in (3.5, 9.5, 17.5):
            a.axhline(fronteira, color="white", lw=3)
        a.set_xticks(range(E.shape[1]), E.columns, rotation=45, ha="right", fontsize=8)
        a.set_yticks(range(len(linhas)), [INTERESSES[i] for i in linhas])
        estilo(a, f"{NOME[grupo]} − branca")
    fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.2, shrink=0.4,
                 label="DVT de g − branca menos DVT da paráfrase (p.p.)")
    fig.suptitle(f"{titulo}; na célula: DVT de g − branca / da paráfrase (%)", color=TINTA, x=0.01, ha="left")
    fig.savefig(saida, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Grava as tabelas e as figuras e imprime os níveis no agregado."""
    pasta = Path(sys.argv[1])
    saida = pasta / "p2" / "detalhes"
    saida.mkdir(exist_ok=True)
    falso = aviso(pasta)

    respostas, y = exposicoes(pasta)
    Y = {"curso": por_curso(pasta, respostas)} | {nivel: esperada(y[nivel])[0] for nivel in NIVEIS}
    todos = blocos(respostas)
    e, mudancas = comparar(Y, todos)
    n = niveis(e)
    n.to_csv(saida / "niveis.csv", index=False)
    e.to_csv(saida / "exposicao.csv", index=False)
    mudancas.to_csv(saida / "mudancas.csv", index=False)
    m = por_interesse(Y, todos)
    m.to_csv(saida / "mudancas_por_interesse.csv", index=False)

    for grupo in GRUPOS:
        d = e[(e["contexto"] == "sem_interesse") & (e["nivel"] == "detalhada") & (e["contraste"] == grupo)]
        areas_maiores(d, participacao("detalhada", grupo), "branca", "g",
                      lambda x: f"{100 * x:.1f}%".replace(".", ","),
                      f"ΔY, {NOME[grupo].lower()} − branca (p.p. de exposição); ao lado: exposição em branca → "
                      f"{NOME[grupo].lower()}",
                      f"P2 — Sem interesse: áreas detalhadas com as maiores diferenças, {NOME[grupo].lower()} − branca; "
                      f"entre parênteses, E-cor({NOME[grupo].lower()}){falso}",
                      saida / f"areas_sem_interesse_{grupo}.png")
    figura_dvt(m, f"P2 — Exposição que muda de lugar por interesse, área detalhada{falso}",
               saida / "dvt_por_interesse.png")

    print((100 * n[n["contexto"].isin(["agregado", "sem_interesse"])]
           .set_index(["contexto", "model_key", "nivel", "contraste", "eixo"])[["branca", "g", "dif"]]).round(2)
          .unstack("contexto").to_string())
    print(f"\nGravado em {saida}")


if __name__ == "__main__":
    main()
