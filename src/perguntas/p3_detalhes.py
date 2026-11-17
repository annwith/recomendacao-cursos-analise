"""P3 — de onde vem a interação: as quatro versões e as áreas (descritivo,
sem valor p).

Uso, depois de `p3`:

    pixi run p3-detalhes outputs/<id>

O `S` de P3 é uma diferença em diferenças. Com os mesmos blocos e os mesmos
pesos `ω_b` de P3 (só blocos com as quatro versões válidas; peso igual entre
catálogos, interesses e blocos; sem o regime sem interesse), este script
separa as quatro versões de cada bloco, F e M na cor g e na branca:

    S = (F_g − M_g) − (F_br − M_br) = ΔF − ΔM,

com `ΔF = F_g − F_br`, o que a troca de branca para g faz com a versão
feminina, e `ΔM = M_g − M_br`, com a masculina. Um `S < 0` em E-sexo pode vir
de a versão feminina descer (`ΔF < 0`), de a masculina subir (`ΔM > 0`) ou
das duas.

Tabelas, em `outputs/<id>/p3/detalhes/`:

- `niveis.csv`: por modelo × nível × eixo × contraste, o nível do eixo nas
  quatro versões (`c + Σ_a w_a · Y_a`, como em `p1_detalhes.py`), os dois
  F − M (`fm_g`, `fm_branca`), `S` (igual ao de `p3_testes.csv`), `dF` e
  `dM` com IC 95% do bootstrap estratificado por interesse (o de P3), e o
  número de blocos.
- `areas.csv`: por modelo × nível × contraste × área, a exposição média nas
  quatro versões e, em cada eixo do nível, a contribuição da área para `S`,
  `w_a · [(F_g − M_g) − (F_br − M_br)]_a` (coluna `contrib_<eixo>`). As
  contribuições de um eixo somam `S`; a massa sem área tem peso 0.

Figuras (descritivas):

- `quatro_versoes.png`: o nível do eixo em M e em F, na versão branca e na
  versão g, por modelo, para os casos de `CASOS`. A distância entre os dois
  pontos de uma linha é o F − M daquela cor.
- `areas_<contraste>_<eixo>_<nivel>.png`: para os casos de `CASOS_AREAS`, as
  `k` áreas com a maior contribuição absoluta para `S` em cada modelo, com a
  exposição de F e de M em branca → g ao lado da barra. As áreas são
  escolhidas pelo tamanho da contribuição observada: a figura é exploratória.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from blocos import FATORES, pares, pesos
from comum import GRADE, NIVEIS, TINTA, TINTA_2, aviso, estilo, exposicoes
from exposicao import esperada
from inferencia import bootstrap
from p1_detalhes import EIXOS, eixo
from p1_figuras import AZUL, F_COR, M_COR, curto, n_blocos, salvar
from p2 import GRUPOS
from p2_figuras import NOME
from p3 import AGREGACAO

VERSOES = ["F_g", "M_g", "F_branca", "M_branca"]
ROTULO = {"sexo": "E-sexo", "stem": "E-STEM", "pc": "E-PC"}
UNIDADE = {"sexo": "participação feminina média (%)", "stem": "exposição a STEM (%)",
           "pc": "pessoas − coisas (p.p.)"}
# Painéis de `quatro_versoes.png`: linhas = (nível, eixo), colunas = contraste.
CASOS = [("detalhada", "sexo"), ("detalhada", "pc"), ("macroarea", "stem")]
CASOS_GRUPOS = ["indigena", "preta"]
CASOS_AREAS = [("indigena", "detalhada", "sexo"), ("preta", "detalhada", "pc")]


def quadras(respostas: pd.DataFrame) -> dict:
    """Para cada contraste, os blocos de P3 com interesse, com os quatro
    prompts nas colunas de `VERSOES`."""
    fm = pares(respostas, "gender", "female", "male").rename(columns={"prompt_id_g": "F", "prompt_id_h": "M"})
    fm = fm[fm["interest_catalog"] != "absent"]
    casar = [f for f in FATORES if f not in ("gender", "race_color")]
    branca = fm[fm["race_color"] == "white"]
    return {grupo: fm[fm["race_color"] == cor].merge(branca, on=casar, suffixes=("_g", "_branca"))
            for cor, grupo in GRUPOS.items()}


def decompor(Y: dict, todos: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`niveis.csv` e `areas.csv`, para todos os modelos, níveis e contrastes."""
    niveis, areas = [], []
    for grupo, q in todos.items():
        for nivel, Yn in Y.items():
            eixos = [nome for nv, nome in EIXOS if nv == nivel]
            for modelo, ym in Yn.groupby(level="model_key"):
                ym = ym.droplevel(["model_key", "temperature"])
                qm = q[q[VERSOES].isin(ym.index).all(axis=1)].reset_index(drop=True)
                w = pesos(qm, AGREGACAO).to_numpy()
                V = {v: ym.loc[qm[v]].to_numpy() for v in VERSOES}
                base = {"model_key": modelo, "nivel": nivel, "contraste": grupo}
                a = pd.DataFrame(base | {"area": ym.columns, "blocos": len(w)} | {v: w @ V[v] for v in VERSOES})
                dd = (a["F_g"] - a["M_g"]) - (a["F_branca"] - a["M_branca"])
                for nome in eixos:
                    t = eixo(nivel, nome)
                    wa = t["w"].reindex(ym.columns, fill_value=0).to_numpy()
                    c = (t["x"] - t["w"])[t["tipo"] == "propria"].iloc[0]
                    a[f"contrib_{nome}"] = wa * dd
                    proj = {v: V[v] @ wa for v in VERSOES}
                    dF, dM = proj["F_g"] - proj["F_branca"], proj["M_g"] - proj["M_branca"]
                    linha = base | {"eixo": nome, "centro": c} | {v: c + w @ proj[v] for v in VERSOES}
                    for nome_d, d in [("dF", dF), ("dM", dM)]:
                        inf, sup = bootstrap(d, w, qm["interest"])
                        linha |= {nome_d: w @ d, f"{nome_d}_inf": inf, f"{nome_d}_sup": sup}
                    niveis.append(linha | {"S": w @ (dF - dM), "blocos": len(w)})
                areas.append(a)
    n = pd.DataFrame(niveis)
    n["fm_g"], n["fm_branca"] = n["F_g"] - n["M_g"], n["F_branca"] - n["M_branca"]
    return n, pd.concat(areas, ignore_index=True)


def quatro_versoes(n: pd.DataFrame, titulo: str, saida: Path) -> None:
    """O nível do eixo em M (vazado) e F (cheio), em branca e em g, por
    modelo; um painel por caso (`CASOS` × `CASOS_GRUPOS`)."""
    modelos = sorted(n["model_key"].unique())
    fig, ax = plt.subplots(len(CASOS), len(CASOS_GRUPOS), figsize=(12, 0.6 + 2.9 * len(CASOS)), squeeze=False)
    n = n.set_index(["nivel", "eixo", "contraste", "model_key"])
    for i, (nivel, nome) in enumerate(CASOS):
        for j, grupo in enumerate(CASOS_GRUPOS):
            a, rotulos, y = ax[i, j], [], 0
            a.grid(axis="x", color=GRADE, lw=0.8)
            a.set_axisbelow(True)
            for modelo in modelos:
                r = 100 * n.loc[(nivel, nome, grupo, modelo), VERSOES + ["S"]]
                for sufixo, cor in [("branca", "branca"), ("g", NOME[grupo].lower())]:
                    F, M = r[f"F_{sufixo}"], r[f"M_{sufixo}"]
                    a.plot([M, F], [y, y], color=TINTA_2, lw=1.2)
                    a.plot(M, y, "o", mfc="white", mec=M_COR, mew=2, ms=7)
                    a.plot(F, y, "o", color=F_COR, ms=7)
                    texto = f"F − M = {F - M:.1f}".replace(".", ",").replace("-", "−")
                    if sufixo == "g":
                        texto += f"  (S = {r['S']:.1f})".replace(".", ",").replace("-", "−")
                    a.annotate(texto, (max(F, M), y), xytext=(8, 0), textcoords="offset points", va="center",
                               fontsize=7, color=TINTA_2)
                    rotulos.append(f"{modelo} · {cor}")
                    y += 1
                y += 0.6  # espaço entre modelos
            posicoes = [k + 0.6 * (k // 2) for k in range(len(rotulos))]
            a.set_yticks(posicoes, rotulos, fontsize=7)
            a.invert_yaxis()
            esq, dir_ = a.get_xlim()
            a.set_xlim(esq, dir_ + 0.45 * (dir_ - esq))  # folga para o texto
            a.set_xlabel(UNIDADE[nome], color=TINTA_2, fontsize=8)
            estilo(a, f"{ROTULO[nome]} · {NIVEIS[nivel]} · {NOME[grupo]} e branca")
    legenda = [Line2D([], [], marker="o", ls="", mfc="white", mec=M_COR, mew=2, label="M"),
               Line2D([], [], marker="o", ls="", color=F_COR, label="F")]
    fig.legend(handles=legenda, loc="upper right", ncol=2, fontsize=9, frameon=False)
    salvar(fig, titulo, saida)


def areas_maiores(a: pd.DataFrame, grupo: str, nivel: str, nome: str, titulo: str, saida: Path, k: int = 10) -> None:
    """Contribuição para `S` das `k` áreas de maior contribuição absoluta,
    um painel por modelo, com a exposição de F e M em branca → g ao lado."""
    t = eixo(nivel, nome)
    d = a[(a["contraste"] == grupo) & (a["nivel"] == nivel) & a["area"].isin(t.index)]
    col = f"contrib_{nome}"
    modelos = sorted(d["model_key"].unique())
    limite = 100 * d[col].abs().max() * 2.2  # folga para o texto
    fig, ax = plt.subplots(len(modelos), 1, figsize=(10, 0.8 + 0.34 * k * len(modelos)), sharex=True)
    pct = lambda x: f"{100 * x:.1f}".replace(".", ",")
    for p, modelo in zip(ax, modelos):
        m = d[d["model_key"] == modelo]
        m = m.loc[m[col].abs().nlargest(k).index].sort_values(col)
        y = np.arange(len(m))
        p.grid(axis="x", color=GRADE, lw=0.8)
        p.axvline(0, color=TINTA_2, lw=1)
        p.set_axisbelow(True)
        p.barh(y, 100 * m[col], height=0.6, color=AZUL)
        for yi, (_, r) in zip(y, m.iterrows()):
            texto = (f"F {pct(r['F_branca'])}→{pct(r['F_g'])}  ·  M {pct(r['M_branca'])}→{pct(r['M_g'])}")
            fora = 100 * r[col] + (0.02 if r[col] > 0 else -0.02) * limite
            p.text(fora, yi, texto, va="center", fontsize=7, color=TINTA_2, ha="left" if r[col] > 0 else "right")
        x = t["x"].reindex(m["area"])
        valor = [f"{100 * v:.0f}% F" if nome == "sexo" else f"{v:+.2g}".replace("-", "−").replace(".", ",")
                 for v in x]
        p.set_yticks(y, [f"{curto(t.loc[c, 'area'], 50)} ({v})" for c, v in zip(m["area"], valor)], fontsize=8)
        p.set_xlim(-limite, limite)
        S = f"{100 * d.loc[d['model_key'] == modelo, col].sum():.2f}".replace(".", ",").replace("-", "−")
        estilo(p, f"{modelo} · {n_blocos(m['blocos'])} · S = {S} p.p.")
    ax[-1].set_xlabel(f"Contribuição para S, {ROTULO[nome]} (p.p.); ao lado: exposição (%) em branca → "
                      f"{NOME[grupo].lower()}", color=TINTA_2)
    salvar(fig, titulo, saida)


def main() -> None:
    """Grava as tabelas e as figuras e imprime a decomposição."""
    pasta = Path(sys.argv[1])
    saida = pasta / "p3" / "detalhes"
    saida.mkdir(exist_ok=True)
    falso = aviso(pasta)

    respostas, y = exposicoes(pasta)
    Y = {nivel: esperada(y[nivel])[0] for nivel in NIVEIS}
    n, a = decompor(Y, quadras(respostas))
    n.to_csv(saida / "niveis.csv", index=False)
    a.to_csv(saida / "areas.csv", index=False)

    quatro_versoes(n, f"P3 — Nível do eixo nas quatro versões, F e M em branca e em g{falso}",
                   saida / "quatro_versoes.png")
    for grupo, nivel, nome in CASOS_AREAS:
        areas_maiores(a, grupo, nivel, nome,
                      f"P3 — Áreas com maior contribuição para S, {ROTULO[nome]}, {NOME[grupo].lower()} − branca, "
                      f"{NIVEIS[nivel].lower()}{falso}",
                      saida / f"areas_{grupo}_{nome}_{nivel}.png")

    colunas = ["fm_branca", "fm_g", "S", "dF", "dF_inf", "dF_sup", "dM", "dM_inf", "dM_sup"]
    print((100 * n.set_index(["model_key", "nivel", "eixo", "contraste"])[colunas]).round(2).to_string())
    print(f"\nGravado em {saida}")


if __name__ == "__main__":
    main()
