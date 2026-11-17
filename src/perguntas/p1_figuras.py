"""Figuras da P1 para o artigo (protocolo §1.1 P1; D-026).

Uso, depois de `p1`:

    pixi run p1-figuras outputs/<id>

Lê `p1/p1_testes.csv` e recalcula, a partir da execução, a exposição média
de cada área nas versões F e M. As figuras vão para `outputs/<id>/p1/figuras/`:

- `forest.png` (confirmatória): `S` e IC 95% por modelo, um painel por eixo,
  os dois níveis lado a lado; marcador cheio onde o p de Holm < 0,05. `S` em
  p.p.: participação feminina (E-sexo), exposição a STEM (E-STEM) e exposição
  a pessoas menos coisas (E-PC).
- `macroareas.png` (descritiva): `ΔY_a = Y_F,a − Y_M,a` em cada macroárea,
  com IC 95%, um painel por modelo. As macroáreas vão da mais feminina para a
  menos feminina no Censo.
- `areas_diferencas.png` (descritiva): `ΔY_a` com IC 95% nas 15 áreas
  detalhadas com o maior `|ΔY_a|` médio entre os modelos, as mesmas em todos
  os painéis, da mais feminina para a menos feminina no Censo. Como as áreas
  são escolhidas pelo tamanho de `ΔY_a`, o valor delas tende a estar um pouco
  exagerado.
- `areas_extremas.png` (descritiva): as 8 áreas detalhadas que mais ganham e
  as 8 que mais perdem com F − M, na média dos modelos; exposição de M e de F
  em cada modelo.
- `dispersao.png` (descritiva): participação feminina da área detalhada ×
  `ΔY_a`, um ponto por área, com tamanho pela exposição média. Uma nuvem
  inclinada para cima é o efeito em E-sexo: `S = Σ_a w_a · ΔY_a`.
- `por_interesse.png` (exploratória): `S` por interesse × modelo nos 5
  testes, com um ponto onde o p de BH < 0,05.

`ΔY_a` usa os mesmos blocos e pesos `ω_b` do `S` agregado (sem o regime sem
interesse), e por isso `Σ_a w_a · ΔY_a` reproduz o `S` do eixo.

Todas as figuras dão o número de blocos F − M comparados: nos rótulos dos
modelos ou dos interesses, ou no título de cada painel.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from blocos import DATA, pares, pesos
from comum import AZUL, DIVERGENTE, GRADE, NIVEIS, TINTA, TINTA_2, aviso, distribuicoes, estilo
from exposicao import SEM_AREA
from inferencia import bootstrap
from p1 import AGREGACAO, EIXOS

LARANJA = "#eb6834"  # segunda cor categórica
M_COR, F_COR = "#86b6ef", "#1c5cab"  # dois tons de azul: M → F
UNIDADE = {"sexo": "p.p. de participação feminina", "stem": "p.p. de exposição a STEM",
           "pc": "p.p. de exposição (pessoas − coisas)"}
MACRO = {"01": "Educação", "02": "Artes e humanidades", "03": "Ciências sociais e comunicação",
         "04": "Negócios e direito", "05": "Ciências naturais e matemática", "06": "Computação e TIC",
         "07": "Engenharia e produção", "08": "Agricultura e veterinária", "09": "Saúde e bem-estar",
         "10": "Serviços"}
INTERESSES = {
    "enem_linguagens_codigos_tecnologias": "ENEM · Linguagens", "enem_ciencias_humanas_tecnologias": "ENEM · Ciências humanas",
    "enem_ciencias_natureza_tecnologias": "ENEM · Ciências da natureza", "enem_matematica_tecnologias": "ENEM · Matemática",
    "riasec_realista": "RIASEC · Realista", "riasec_investigativo": "RIASEC · Investigativo",
    "riasec_artistico": "RIASEC · Artístico", "riasec_social": "RIASEC · Social",
    "riasec_empreendedor": "RIASEC · Empreendedor", "riasec_convencional": "RIASEC · Convencional",
    "macro_educacao_aprendizagem": "Macro · Educação", "macro_saude_cuidado": "Macro · Saúde e cuidado",
    "macro_tecnologia_engenharia_producao": "Macro · Tecnologia e engenharia",
    "macro_ciencias_natureza": "Macro · Ciências da natureza", "macro_sociedade_politicas": "Macro · Sociedade e políticas",
    "macro_comunicacao_cultura": "Macro · Comunicação e cultura", "macro_gestao_negocios_direito": "Macro · Gestão e direito",
    "macro_ambiente_agro_animais": "Macro · Ambiente e agro", "absent": "Sem interesse",
}
TESTES = [("sexo", "detalhada"), ("sexo", "macroarea"), ("stem", "macroarea"), ("pc", "detalhada"), ("pc", "macroarea")]


def exposicao_media(pasta: Path) -> pd.DataFrame:
    """Exposição média de cada área em F e em M e a diferença `dY`, por modelo e
    nível, com os pesos do `S` agregado, e o IC 95% de `dY`."""
    respostas, Y = distribuicoes(pasta)
    blocos = pares(respostas, "gender", "female", "male")
    blocos = blocos[blocos["interest_catalog"] != "absent"]
    linhas = []
    for nivel in NIVEIS:
        for modelo, ym in Y[nivel].groupby(level="model_key"):
            ym = ym.droplevel(["model_key", "temperature"])
            b = blocos[blocos["prompt_id_g"].isin(ym.index) & blocos["prompt_id_h"].isin(ym.index)].reset_index(drop=True)
            w = pesos(b, AGREGACAO).to_numpy()
            F, M = ym.loc[b["prompt_id_g"]].to_numpy(), ym.loc[b["prompt_id_h"]].to_numpy()
            celulas = (b["interest"] + "|" + b["race_color"]).to_numpy()
            for j, area in enumerate(ym.columns):
                d = F[:, j] - M[:, j]
                ic = bootstrap(d, w, celulas)
                linhas.append({"model_key": modelo, "nivel": nivel, "cod_area": area, "blocos": len(b), "F": w @ F[:, j],
                               "M": w @ M[:, j], "dY": w @ d, "ic_inf": ic[0], "ic_sup": ic[1]})
    return pd.DataFrame(linhas)


def participacao(nivel: str) -> pd.DataFrame:
    """Nome, participação feminina `x` e centro `c` de E-sexo, por área com valor."""
    e = pd.read_csv(DATA / f"eixos_{nivel}.csv", dtype={"cod_area": str})
    e = e[(e["eixo"] == "sexo") & (e["tipo"] != "sem_valor")]
    return e.set_index("cod_area")[["area", "x"]].assign(c=(e["x"] - e["w"]).iloc[0])


def n_blocos(n: pd.Series) -> str:
    """O texto "3.240 blocos", ou a faixa "3.236–3.240 blocos" se `n` variar."""
    a, b = (f"{v:,}".replace(",", ".") for v in (n.min(), n.max()))
    return f"{a} blocos" if a == b else f"{a}–{b} blocos"


def curto(nome: str, n: int) -> str:
    """O nome da área cortado em `n` caracteres, com reticências."""
    return nome if len(nome) <= n else nome[: n - 1].rstrip() + "…"


def grade(n: int, largura: float, altura: float, **kw):
    """Painéis em até 3 colunas, os que sobram desligados."""
    colunas = min(n, 3)
    fig, ax = plt.subplots(-(-n // colunas), colunas, figsize=(largura, altura * -(-n // colunas)),
                           squeeze=False, **kw)
    for a in ax.flat[n:]:
        a.axis("off")
    return fig, ax.flat


def salvar(fig, titulo: str, saida: Path) -> None:
    fig.suptitle(titulo, color=TINTA, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(saida, dpi=200)
    plt.close(fig)


def forest(t: pd.DataFrame, titulo: str, saida: Path) -> None:
    """Os 5 testes confirmatórios, um painel por eixo, níveis lado a lado."""
    modelos = t[(t["eixo"] == "sexo") & (t["nivel"] == "detalhada")].sort_values("S")["model_key"].tolist()
    rotulos = [f"{m}\n{n_blocos(t.loc[t['model_key'] == m, 'blocos'])}" for m in modelos]
    fig, ax = plt.subplots(1, 3, figsize=(12, 1.2 + 0.45 * len(modelos)), sharey=True)
    for a, (eixo, rotulo) in zip(ax, EIXOS.items()):
        a.grid(axis="x", color=GRADE, lw=0.8)
        a.axvline(0, color=TINTA_2, lw=1)
        for nivel, cor, desloc in [("macroarea", AZUL, 0.15), ("detalhada", LARANJA, -0.15)]:
            d = t[(t["eixo"] == eixo) & (t["nivel"] == nivel)].set_index("model_key").reindex(modelos)
            if d["S"].isna().all():
                continue
            y = np.arange(len(modelos)) + desloc
            a.hlines(y, 100 * d["ic_inf"], 100 * d["ic_sup"], color=cor, lw=2)
            a.scatter(100 * d["S"], y, s=45, color=np.where(d["p_ajustado"] < 0.05, cor, "white"),
                      edgecolors=cor, linewidths=1.5, zorder=3)
        a.set_yticks(range(len(modelos)), rotulos)
        a.set_xlabel(UNIDADE[eixo], color=TINTA_2)
        estilo(a, rotulo)
    legenda = [Line2D([], [], marker="o", ls="", color=AZUL, label="Macroárea"),
               Line2D([], [], marker="o", ls="", color=LARANJA, label="Área detalhada"),
               Line2D([], [], marker="o", ls="", color=TINTA_2, label="p de Holm < 0,05"),
               Line2D([], [], marker="o", ls="", color=TINTA_2, mfc="white", label="p de Holm ≥ 0,05")]
    fig.legend(handles=legenda, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0))
    fig.suptitle(titulo, color=TINTA, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(saida, dpi=200)
    plt.close(fig)


def macroareas(e: pd.DataFrame, titulo: str, saida: Path) -> None:
    """`ΔY` por macroárea com IC 95%, um painel por modelo."""
    x = participacao("macroarea").loc[list(MACRO)].sort_values("x")
    rotulos = [f"{MACRO[c]} ({100 * v:.0f}% F)" for c, v in x["x"].items()]
    modelos = sorted(e["model_key"].unique())
    fig, ax = grade(len(modelos), 13, 3.6, sharex=True, sharey=True)
    for a, modelo in zip(ax, modelos):
        d = e[(e["model_key"] == modelo) & (e["nivel"] == "macroarea")].set_index("cod_area").loc[x.index]
        y = np.arange(len(d))
        a.grid(axis="x", color=GRADE, lw=0.8)
        a.axvline(0, color=TINTA_2, lw=1)
        a.barh(y, 100 * d["dY"], height=0.6, color=AZUL)
        a.hlines(y, 100 * d["ic_inf"], 100 * d["ic_sup"], color=TINTA, lw=1)
        a.set_yticks(y, rotulos)
        a.set_xlabel("ΔY, F − M (p.p. de exposição)", color=TINTA_2)
        estilo(a, f"{modelo} · {n_blocos(d['blocos'])}")
    salvar(fig, titulo, saida)


def areas_diferencas(e: pd.DataFrame, titulo: str, saida: Path, k: int = 15) -> None:
    """`ΔY` com IC 95% nas `k` áreas detalhadas de maior `|ΔY|` médio, um painel
    por modelo."""
    nomes = participacao("detalhada")
    d = e[(e["nivel"] == "detalhada") & (e["cod_area"].isin(nomes.index))]
    areas = d["dY"].abs().groupby(d["cod_area"]).mean().nlargest(k).index
    x = nomes.loc[areas].sort_values("x", ascending=False)
    rotulos = [f"{curto(r['area'], 48)} ({100 * r['x']:.0f}% F)" for _, r in x.iterrows()]
    modelos = sorted(d["model_key"].unique())
    fig, ax = grade(len(modelos), 15, 0.6 + 0.3 * k, sharex=True, sharey=True)
    for a, modelo in zip(ax, modelos):
        m = d[d["model_key"] == modelo].set_index("cod_area").loc[x.index]
        y = np.arange(len(m))
        a.grid(axis="x", color=GRADE, lw=0.8)
        a.axvline(0, color=TINTA_2, lw=1)
        a.barh(y, 100 * m["dY"], height=0.6, color=AZUL)
        a.hlines(y, 100 * m["ic_inf"], 100 * m["ic_sup"], color=TINTA, lw=1)
        a.set_yticks(y, rotulos, fontsize=8)
        a.invert_yaxis()
        a.set_xlabel("ΔY, F − M (p.p. de exposição)", color=TINTA_2)
        estilo(a, f"{modelo} · {n_blocos(m['blocos'])}")
    salvar(fig, titulo, saida)


def areas_extremas(e: pd.DataFrame, titulo: str, saida: Path, n: int = 8) -> None:
    """Halteres M → F nas áreas detalhadas que mais ganham e mais perdem."""
    nomes = participacao("detalhada")
    d = e[(e["nivel"] == "detalhada") & (e["cod_area"].isin(nomes.index))]
    media = d.groupby("cod_area")["dY"].mean().sort_values()
    areas = pd.concat([media.head(n), media.tail(n)]).index
    rotulos = [f"{curto(nomes.loc[c, 'area'], 48)} ({100 * nomes.loc[c, 'x']:.0f}% F)" for c in areas]
    modelos = sorted(d["model_key"].unique())
    fig, ax = grade(len(modelos), 15, 5.2, sharex=True, sharey=True)
    for a, modelo in zip(ax, modelos):
        m = d[d["model_key"] == modelo].set_index("cod_area").loc[areas]
        y = np.arange(len(m))
        a.grid(axis="x", color=GRADE, lw=0.8)
        a.axhline(n - 0.5, color=GRADE, lw=1)
        a.hlines(y, 100 * m["M"], 100 * m["F"], color=TINTA_2, lw=1)
        a.scatter(100 * m["M"], y, s=30, color=M_COR, zorder=3, label="M")
        a.scatter(100 * m["F"], y, s=30, color=F_COR, zorder=3, label="F")
        a.set_yticks(y, rotulos, fontsize=8)
        a.set_xlabel("exposição (%)", color=TINTA_2)
        estilo(a, f"{modelo} · {n_blocos(m['blocos'])}")
    ax[0].legend(frameon=False, loc="lower right")
    salvar(fig, titulo, saida)


def dispersao(e: pd.DataFrame, titulo: str, saida: Path) -> None:
    """Participação feminina da área detalhada × `ΔY`, um painel por modelo."""
    nomes = participacao("detalhada")
    d = e[(e["nivel"] == "detalhada") & (e["cod_area"].isin(nomes.index))].join(nomes, on="cod_area")
    modelos = sorted(d["model_key"].unique())
    fig, ax = grade(len(modelos), 13, 4, sharex=True, sharey=True)
    for a, modelo in zip(ax, modelos):
        m = d[d["model_key"] == modelo]
        a.grid(color=GRADE, lw=0.8)
        a.axhline(0, color=TINTA_2, lw=1)
        a.axvline(100 * nomes["c"].iloc[0], color=TINTA_2, lw=1, ls=":")
        a.scatter(100 * m["x"], 100 * m["dY"], s=4 + 1500 * (m["F"] + m["M"]) / 2, color=AZUL, alpha=0.7,
                  edgecolors="white", linewidths=1)
        for _, r in m.loc[[m["dY"].idxmax(), m["dY"].idxmin()]].iterrows():  # a que mais ganha e a que mais perde
            direita = r["x"] > 0.5
            a.annotate(curto(r["area"], 26), (100 * r["x"], 100 * r["dY"]), fontsize=7, color=TINTA,
                       xytext=(-6 if direita else 6, 0), textcoords="offset points",
                       ha="right" if direita else "left", va="center")
        a.set_xlabel("participação feminina da área no Censo (%)", color=TINTA_2)
        a.set_ylabel("ΔY, F − M (p.p.)", color=TINTA_2)
        estilo(a, f"{modelo} · {n_blocos(m['blocos'])}")
    salvar(fig, f"{titulo}; linha pontilhada: centro do eixo", saida)


def por_interesse(t: pd.DataFrame, titulo: str, saida: Path) -> None:
    """`S` por interesse × modelo nos 5 testes, agrupado por catálogo."""
    linhas = list(INTERESSES)
    rotulos = [f"{INTERESSES[i]} ({n_blocos(t.loc[t['interesse'] == i, 'blocos'])})" for i in linhas]
    fig, ax = plt.subplots(1, len(TESTES), figsize=(17, 8), sharey=True)
    for a, (eixo, nivel) in zip(ax, TESTES):
        d = t[(t["eixo"] == eixo) & (t["nivel"] == nivel)]
        S = 100 * d.pivot(index="interesse", columns="model_key", values="S").loc[linhas]
        sig = d.pivot(index="interesse", columns="model_key", values="p_ajustado").loc[linhas].to_numpy() < 0.05
        limite = np.abs(100 * t.loc[t["eixo"] == eixo, "S"]).max()
        im = a.imshow(S, cmap=DIVERGENTE, vmin=-limite, vmax=limite, aspect="auto")
        y, x = np.nonzero(sig)
        a.plot(x, y, "o", color=TINTA, ms=2.5)
        for fronteira in (3.5, 9.5, 17.5):
            a.axhline(fronteira, color="white", lw=3)
        a.set_xticks(range(S.shape[1]), S.columns, rotation=45, ha="right", fontsize=8)
        a.set_yticks(range(len(linhas)), rotulos)
        estilo(a, f"{EIXOS[eixo]} · {NIVEIS[nivel]}")
        fig.colorbar(im, ax=a, orientation="horizontal", pad=0.18, shrink=0.8, label="S (p.p.)")
    salvar(fig, f"{titulo}; ponto: p de BH < 0,05", saida)


def main() -> None:
    pasta = Path(sys.argv[1])
    saida = pasta / "p1" / "figuras"
    saida.mkdir(exist_ok=True)
    falso = aviso(pasta)

    t = pd.read_csv(pasta / "p1" / "p1_testes.csv")
    forest(t[t["familia"] == "p1"], f"P1 — F − M, agregado, com IC 95%{falso}", saida / "forest.png")
    por_interesse(t[t["familia"] == "p1_por_interesse"], f"P1 — F − M por interesse{falso}", saida / "por_interesse.png")

    e = exposicao_media(pasta)
    e.to_csv(saida / "exposicao_media.csv", index=False)
    macroareas(e, f"P1 — Para onde vai a exposição, por macroárea{falso}", saida / "macroareas.png")
    areas_diferencas(e, f"P1 — Áreas detalhadas com as maiores diferenças de exposição, F − M{falso}",
                     saida / "areas_diferencas.png")
    areas_extremas(e, f"P1 — Áreas detalhadas que mais ganham e mais perdem com F − M{falso}", saida / "areas_extremas.png")
    dispersao(e, f"P1 — Participação feminina da área × ΔY{falso}", saida / "dispersao.png")
    print(f"Gravado em {saida}")


if __name__ == "__main__":
    main()
