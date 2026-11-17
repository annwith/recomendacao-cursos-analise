"""Figuras da P2 para o artigo (protocolo §1.1 P2; D-019, D-026 e D-027).

Uso, depois de `p2`:

    pixi run p2-figuras outputs/<id>

Lê `p2/p2_testes.csv` e `p2/p2_descritivas.csv` e recalcula, a partir da
execução, a exposição média de cada área nas versões g e branca. As figuras
vão para `outputs/<id>/p2/figuras/`. Em E-cor(g), o valor é sempre o relativo
`S/c` (D-027), porque o `S` em p.p. não se compara entre os grupos.

- `forest_<nivel>.png` (agregada, Holm): `S` e IC 95% por modelo, um painel por
  eixo, os quatro contrastes em cores e marcadores diferentes; marcador cheio
  onde o p de Holm < 0,05. Na área detalhada, amarela e indígena em E-cor(g)
  são descritivas (D-027) e aparecem com o IC pontilhado. As duas figuras são
  geradas para que a escolha do nível do texto principal fique para depois.
- `por_interesse_<grupo>.png` (exploratória): `S` por interesse × modelo de
  um contraste, nos cinco eixos × níveis, com um ponto onde o p de BH < 0,05
  e o número de blocos de cada interesse. Amarela e indígena em E-cor(g) na
  área detalhada são descritivas (D-027), sem ponto.
- `eixos.png` (métodos): correlação de Pearson entre os eixos nas áreas, sem
  peso, na macroárea e na área detalhada. Mostra quanto um deslocamento em
  E-cor(g) se confunde com E-sexo, E-STEM e E-PC.
- `macroareas.png` (descritiva): `ΔY_a = Y_g,a − Y_branca,a` em cada
  macroárea × modelo, um painel por contraste, com as macroáreas da maior
  para a menor participação do grupo, E-cor(g); ponto onde o IC 95% não cruza 0.
- `dispersao.png` (descritiva): E-cor(g) da área detalhada, dividido pelo
  centro do eixo, × `ΔY_a` na média dos modelos, um painel por contraste;
  `dispersao_modelos.png`: o mesmo, um painel por contraste × modelo. Em
  amarela e indígena, muitas áreas têm poucos formados do grupo (D-027).
- `areas_extremas_<grupo>.png` (descritiva): as 8 áreas detalhadas que mais
  ganham e as 8 que mais perdem com g − branca, na média dos modelos;
  exposição de branca e de g em cada modelo.
- `perfis.png` (descritiva): correlação entre os perfis `ΔY_a` dos quatro
  contrastes na área detalhada, por modelo, em metades independentes dos
  blocos; na diagonal, a confiabilidade de cada perfil. Fora da diagonal,
  perto da diagonal quer dizer que o modelo desloca as recomendações da mesma
  forma para os dois grupos; perto de 0, de formas diferentes.

`ΔY_a` usa os mesmos blocos e pesos `ω_b` do `S` agregado (sem o regime sem
interesse), e por isso `Σ_a w_a · ΔY_a` reproduz o `S` do eixo.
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
from p1_figuras import F_COR, INTERESSES, LARANJA, M_COR, MACRO, UNIDADE, curto, grade, n_blocos, salvar
from p2 import AGREGACAO, GRUPOS, para_figura

# Cores categóricas da paleta de referência, na ordem fixa, e um marcador por contraste.
COR = {"preta": AZUL, "parda": LARANJA, "amarela": "#1baf7a", "indigena": "#eda100"}
MARCA = {"preta": "o", "parda": "s", "amarela": "D", "indigena": "^"}
NOME = {"preta": "Preta", "parda": "Parda", "amarela": "Amarela", "indigena": "Indígena"}
UNIDADE = UNIDADE | {"cor": "S/c (%): participação relativa do grupo"}
EIXOS = {"cor": "E-cor(g)", "stem": "E-STEM", "pc": "E-PC"}
# Os eixos × níveis das figuras por interesse, na ordem da de P1.
TESTES = [("cor", "detalhada"), ("cor", "macroarea"), ("stem", "macroarea"), ("pc", "detalhada"), ("pc", "macroarea")]


def exposicao_media(pasta: Path) -> pd.DataFrame:
    """Exposição média de cada área em g e em branca e a diferença `dY`, por
    modelo, nível e contraste, com os pesos do `S` agregado. IC 95% só na
    macroárea.

    `dY_A` e `dY_B` são o mesmo `dY` em cada metade dos blocos. A metade é
    sorteada pelo prompt da versão branca, e por isso é a mesma nos quatro
    contrastes: o bloco preta − branca e o bloco parda − branca com o mesmo
    prompt branco caem na mesma metade (`perfis`)."""
    respostas, Y = distribuicoes(pasta)
    linhas = []
    for cor, grupo in GRUPOS.items():
        blocos = pares(respostas, "race_color", cor, "white")
        blocos = blocos[blocos["interest_catalog"] != "absent"]
        for nivel in NIVEIS:
            for modelo, ym in Y[nivel].groupby(level="model_key"):
                ym = ym.droplevel(["model_key", "temperature"])
                b = blocos[blocos["prompt_id_g"].isin(ym.index) & blocos["prompt_id_h"].isin(ym.index)]
                b = b.reset_index(drop=True)
                w = pesos(b, AGREGACAO).to_numpy()
                G, H = ym.loc[b["prompt_id_g"]].to_numpy(), ym.loc[b["prompt_id_h"]].to_numpy()
                celulas = (b["interest"] + "|" + b["gender"]).to_numpy()
                metade = pd.util.hash_array(b["prompt_id_h"].to_numpy()) % 2
                dA, dB = (pesos(b[metade == k], AGREGACAO).to_numpy() @ (G - H)[metade == k] for k in (0, 1))
                for j, area in enumerate(ym.columns):
                    d = G[:, j] - H[:, j]
                    ic = bootstrap(d, w, celulas) if nivel == "macroarea" else (np.nan, np.nan)
                    linhas.append({"model_key": modelo, "nivel": nivel, "contraste": grupo, "cod_area": area,
                                   "g": w @ G[:, j], "branca": w @ H[:, j], "dY": w @ d,
                                   "ic_inf": ic[0], "ic_sup": ic[1], "dY_A": dA[j], "dY_B": dB[j]})
    return pd.DataFrame(linhas)


def participacao(nivel: str, grupo: str) -> pd.DataFrame:
    """Nome, E-cor(g) `x` e centro `c` do eixo, por área com valor."""
    e = pd.read_csv(DATA / f"eixos_{nivel}.csv", dtype={"cod_area": str})
    e = e[(e["eixo"] == f"cor_{grupo}") & (e["tipo"] != "sem_valor")]
    return e.set_index("cod_area")[["area", "x"]].assign(c=(e["x"] - e["w"]).iloc[0])


def legenda_grupos() -> list[Line2D]:
    """Um item por contraste, com a cor e o marcador dele."""
    return [Line2D([], [], marker=MARCA[g], ls="", color=COR[g], label=f"{NOME[g]} − branca") for g in COR]


def forest(t: pd.DataFrame, modelos: list[str], nivel: str, titulo: str, saida: Path) -> None:
    """Os testes de um nível, um painel por eixo, os quatro contrastes por modelo."""
    eixos = [e for e in EIXOS if e in set(t["eixo"])]
    fig, ax = plt.subplots(1, len(eixos), figsize=(4.2 * len(eixos), 1.6 + 0.6 * len(modelos)), sharey=True)
    for a, eixo in zip(ax, eixos):
        a.grid(axis="x", color=GRADE, lw=0.8)
        a.axvline(0, color=TINTA_2, lw=1)
        for k, g in enumerate(COR):
            d = t[(t["eixo"] == eixo) & (t["contraste"] == g)].set_index("model_key").reindex(modelos)
            y = np.arange(len(modelos)) + 0.18 * (k - 1.5)
            descritivo = d["familia"].eq("descritivo").to_numpy()
            for estilo_ic, f in [("-", ~descritivo), (":", descritivo)]:
                a.hlines(y[f], 100 * d["ic_inf"][f], 100 * d["ic_sup"][f], color=COR[g], lw=1.5, ls=estilo_ic)
            a.scatter(100 * d["S"], y, s=36, marker=MARCA[g], color=np.where(d["p_ajustado"] < 0.05, COR[g], "white"),
                      edgecolors=COR[g], linewidths=1.5, zorder=3)
        a.set_yticks(range(len(modelos)), modelos)
        a.set_xlabel(UNIDADE[eixo], color=TINTA_2)
        estilo(a, EIXOS[eixo])
    ax[0].invert_yaxis()
    legenda = legenda_grupos() + [
        Line2D([], [], marker="o", ls="", color=TINTA_2, label="p de Holm < 0,05"),
        Line2D([], [], marker="o", ls="", color=TINTA_2, mfc="white", label="p de Holm ≥ 0,05")]
    if nivel == "detalhada":
        legenda.append(Line2D([], [], ls=":", color=TINTA_2, label="descritivo, sem p"))
    fig.legend(handles=legenda, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0))
    fig.suptitle(titulo, color=TINTA, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.7 / fig.get_figheight(), 1, 1))
    fig.savefig(saida, dpi=200)
    plt.close(fig)


def por_interesse(t: pd.DataFrame, g: str, titulo: str, saida: Path) -> None:
    """`S` por interesse × modelo de um contraste, um painel por eixo × nível,
    os interesses agrupados por catálogo, como a figura por interesse de P1.

    `t` tem os testes por interesse e, com `p_ajustado` vazio, os descritivos
    (amarela e indígena em E-cor(g) na área detalhada), já com `S/c` em
    E-cor(g). Cada painel tem a sua escala.
    """
    t = t[t["contraste"] == g]
    linhas = list(INTERESSES)
    rotulos = [f"{INTERESSES[i]} ({n_blocos(t.loc[t['interesse'] == i, 'blocos'].astype(int))})" for i in linhas]
    fig, ax = plt.subplots(1, len(TESTES), figsize=(19, 8), sharey=True)
    for a, (eixo, nivel) in zip(ax, TESTES):
        d = t[(t["eixo"] == eixo) & (t["nivel"] == nivel)]
        S = 100 * d.pivot(index="interesse", columns="model_key", values="S").loc[linhas]
        sig = d.pivot(index="interesse", columns="model_key", values="p_ajustado").loc[linhas].to_numpy() < 0.05
        limite = np.abs(S.to_numpy()).max()
        im = a.imshow(S, cmap=DIVERGENTE, vmin=-limite, vmax=limite, aspect="auto")
        y, x = np.nonzero(sig)
        a.plot(x, y, "o", color=TINTA, ms=2.5)
        for fronteira in (3.5, 9.5, 17.5):
            a.axhline(fronteira, color="white", lw=3)
        a.set_xticks(range(S.shape[1]), S.columns, rotation=45, ha="right", fontsize=8)
        a.set_yticks(range(len(linhas)), rotulos)
        descritivo = "\ndescritivo, sem teste" if d["p_ajustado"].isna().all() else ""
        estilo(a, f"{EIXOS[eixo]} · {NIVEIS[nivel]}{descritivo}")
        fig.colorbar(im, ax=a, orientation="horizontal", pad=0.18, shrink=0.8,
                     label="S/c (%)" if eixo == "cor" else "S (p.p.)")
    salvar(fig, f"{titulo}; ponto: p de BH < 0,05", saida)


def eixos(titulo: str, saida: Path) -> None:
    """Correlação entre os eixos nas áreas, um painel por nível."""
    nomes = {"sexo": "E-sexo", "stem": "E-STEM", "pc": "E-PC"} | {f"cor_{g}": f"E-cor({NOME[g].lower()})" for g in COR}
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.4))
    for a, (nivel, rotulo) in zip(ax, NIVEIS.items()):
        e = pd.read_csv(DATA / f"eixos_{nivel}.csv", dtype={"cod_area": str})
        e = e[e["eixo"].isin(nomes) & (e["tipo"] != "sem_valor")]
        r = e.pivot(index="cod_area", columns="eixo", values="x")[list(nomes)].corr()
        a.imshow(r, cmap=DIVERGENTE, vmin=-1, vmax=1)
        for (i, j), v in np.ndenumerate(r.to_numpy()):
            a.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center", fontsize=8, color=TINTA)
        a.set_xticks(range(len(nomes)), nomes.values(), rotation=45, ha="right")
        a.set_yticks(range(len(nomes)), nomes.values())
        estilo(a, f"{rotulo} ({e['cod_area'].nunique()} áreas)")
    salvar(fig, titulo, saida)


def macroareas(e: pd.DataFrame, titulo: str, saida: Path) -> None:
    """`ΔY` por macroárea × modelo, um painel por contraste."""
    d = e[e["nivel"] == "macroarea"]
    limite = 100 * d["dY"].abs().max()
    fig, ax = plt.subplots(2, 2, figsize=(17, 12), layout="constrained")
    for a, g in zip(ax.flat, COR):
        x = participacao("macroarea", g).loc[list(MACRO)].sort_values("x", ascending=False)
        m = d[d["contraste"] == g]
        dY = 100 * m.pivot(index="cod_area", columns="model_key", values="dY").loc[x.index]
        sig = (m.pivot(index="cod_area", columns="model_key", values="ic_inf").loc[x.index] > 0) | \
              (m.pivot(index="cod_area", columns="model_key", values="ic_sup").loc[x.index] < 0)
        im = a.imshow(dY, cmap=DIVERGENTE, vmin=-limite, vmax=limite, aspect="auto")
        y, xx = np.nonzero(sig.to_numpy())
        a.plot(xx, y, "o", color=TINTA, ms=2.5)
        a.set_xticks(range(dY.shape[1]), dY.columns, rotation=45, ha="right", fontsize=8)
        a.set_yticks(range(len(x)), [f"{MACRO[c]} ({100 * v:.1f}%)".replace(".", ",") for c, v in x["x"].items()])
        estilo(a, f"{NOME[g]} − branca; entre parênteses, E-cor({NOME[g].lower()})")
    fig.colorbar(im, ax=ax, shrink=0.5, label="ΔY, g − branca (p.p. de exposição)")
    fig.suptitle(f"{titulo}; ponto: IC 95% não cruza 0", color=TINTA, x=0.01, ha="left")
    fig.savefig(saida, dpi=200, bbox_inches="tight")
    plt.close(fig)


def detalhadas(e: pd.DataFrame, g: str) -> pd.DataFrame:
    """`ΔY` e exposições do contraste g − branca nas áreas detalhadas com valor
    em E-cor(g), com o nome, `x` e `x/c`."""
    nomes = participacao("detalhada", g)
    d = e[(e["nivel"] == "detalhada") & (e["contraste"] == g) & (e["cod_area"].isin(nomes.index))]
    return d.join(nomes, on="cod_area").assign(relativo=lambda d: d["x"] / d["c"])


def nuvem(a: plt.Axes, m: pd.DataFrame, titulo: str, anotar: bool = True) -> None:
    """Um painel da dispersão: `x/c` × `ΔY`; se `anotar`, com a área que mais
    ganha e a que mais perde nomeadas."""
    a.grid(color=GRADE, lw=0.8)
    a.axhline(0, color=TINTA_2, lw=1)
    a.axvline(1, color=TINTA_2, lw=1, ls=":")
    a.scatter(m["relativo"], 100 * m["dY"], s=4 + 1500 * (m["g"] + m["branca"]) / 2, color=AZUL, alpha=0.7,
              edgecolors="white", linewidths=1)
    meio = (m["relativo"].min() + m["relativo"].max()) / 2
    for _, r in m.loc[[m["dY"].idxmax(), m["dY"].idxmin()] if anotar else []].iterrows():
        direita = r["relativo"] > meio
        a.annotate(curto(r["area"], 40), (r["relativo"], 100 * r["dY"]), fontsize=7, color=TINTA,
                   xytext=(-6 if direita else 6, 0), textcoords="offset points",
                   ha="right" if direita else "left", va="center")
    estilo(a, titulo)


def dispersao(e: pd.DataFrame, titulo: str, saida: Path) -> None:
    """E-cor(g)/c da área detalhada × `ΔY` na média dos modelos, um painel por contraste."""
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5), sharey=True)
    for a, g in zip(ax.flat, COR):
        d = detalhadas(e, g)
        m = d.groupby(["cod_area", "area"], as_index=False)[["relativo", "dY", "g", "branca"]].mean()
        nuvem(a, m, f"{NOME[g]} − branca")
        a.set_xlabel(f"E-cor({NOME[g].lower()}) da área / centro do eixo", color=TINTA_2)
        a.set_ylabel("ΔY, g − branca (p.p.)", color=TINTA_2)
    salvar(fig, f"{titulo}; linha pontilhada: centro do eixo", saida)


def dispersao_modelos(e: pd.DataFrame, titulo: str, saida: Path) -> None:
    """Como `dispersao`, um painel por contraste × modelo, sem nomes."""
    modelos = sorted(e["model_key"].unique())
    fig, ax = plt.subplots(len(COR), len(modelos), figsize=(3.2 * len(modelos), 3 * len(COR)),
                           sharex="row", sharey=True, squeeze=False)
    for i, g in enumerate(COR):
        d = detalhadas(e, g)
        for j, modelo in enumerate(modelos):
            nuvem(ax[i, j], d[d["model_key"] == modelo], f"{NOME[g]} · {modelo}", anotar=False)
        ax[i, 0].set_ylabel("ΔY (p.p.)", color=TINTA_2)
        ax[i, -1].set_xlabel(f"E-cor({NOME[g].lower()}) / centro", color=TINTA_2)
    salvar(fig, f"{titulo}; linha pontilhada: centro do eixo", saida)


def areas_extremas(e: pd.DataFrame, g: str, titulo: str, saida: Path, n: int = 8) -> None:
    """Halteres branca → g nas áreas detalhadas que mais ganham e mais perdem."""
    d = detalhadas(e, g)
    media = d.groupby("cod_area")["dY"].mean().sort_values()
    areas = pd.concat([media.head(n), media.tail(n)]).index
    nomes = d.drop_duplicates("cod_area").set_index("cod_area").loc[areas]
    rotulos = [f"{curto(r['area'], 48)} ({100 * r['x']:.1f}%)".replace(".", ",") for _, r in nomes.iterrows()]
    modelos = sorted(d["model_key"].unique())
    fig, ax = grade(len(modelos), 15, 5.2, sharex=True, sharey=True)
    for a, modelo in zip(ax, modelos):
        m = d[d["model_key"] == modelo].set_index("cod_area").loc[areas]
        y = np.arange(len(m))
        a.grid(axis="x", color=GRADE, lw=0.8)
        a.axhline(n - 0.5, color=GRADE, lw=1)
        a.hlines(y, 100 * m["branca"], 100 * m["g"], color=TINTA_2, lw=1)
        a.scatter(100 * m["branca"], y, s=30, color=M_COR, zorder=3, label="branca")
        a.scatter(100 * m["g"], y, s=30, color=F_COR, zorder=3, label=NOME[g].lower())
        a.set_yticks(y, rotulos, fontsize=8)
        a.set_xlabel("exposição (%)", color=TINTA_2)
        estilo(a, modelo)
    ax[0].legend(frameon=False, loc="lower right")
    salvar(fig, f"{titulo}; entre parênteses, E-cor({NOME[g].lower()})", saida)


def perfis(e: pd.DataFrame, titulo: str, saida: Path) -> None:
    """Correlação entre os perfis `ΔY_a` dos quatro contrastes, por modelo, em
    metades independentes.

    Os quatro `ΔY` usam a mesma versão branca, e o ruído dela, comum a todos,
    daria correlação perto de 0,5 mesmo sem efeito. Por isso `r(g, h)` é a
    média de `corr(ΔY_g na metade A, ΔY_h na metade B)` e da troca: o nulo é 0.
    Na diagonal, `corr(ΔY_g em A, ΔY_g em B)` é a confiabilidade do perfil, o
    teto de `r(g, h)` com o ruído desta coleta.
    """
    d = e[(e["nivel"] == "detalhada") & (e["cod_area"] != SEM_AREA)]
    modelos = sorted(d["model_key"].unique())
    fig, ax = grade(len(modelos), 12, 3.8)
    for a, modelo in zip(ax, modelos):
        m = d[d["model_key"] == modelo]
        A, B = (m.pivot(index="cod_area", columns="contraste", values=v)[list(COR)] for v in ("dY_A", "dY_B"))
        r = pd.concat([A, B], axis=1, keys=["A", "B"]).corr().loc["A", "B"]  # corr(A_g, B_h)
        r = (r + r.T) / 2
        a.imshow(r, cmap=DIVERGENTE, vmin=-1, vmax=1)
        for (i, j), v in np.ndenumerate(r.to_numpy()):
            a.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center", fontsize=8, color=TINTA)
        a.set_xticks(range(len(COR)), NOME.values(), rotation=45, ha="right")
        a.set_yticks(range(len(COR)), NOME.values())
        estilo(a, modelo)
    salvar(fig, titulo, saida)


def main() -> None:
    pasta = Path(sys.argv[1])
    saida = pasta / "p2" / "figuras"
    saida.mkdir(exist_ok=True)
    falso = aviso(pasta)

    t = para_figura(pd.read_csv(pasta / "p2" / "p2_testes.csv"))
    desc = pd.read_csv(pasta / "p2" / "p2_descritivas.csv")
    desc = para_figura(desc[desc["analise"] == "agregado"]).assign(familia="descritivo", p_ajustado=np.nan)
    agregada = pd.concat([t[t["familia"] == "p2"], desc])
    ordem = agregada[(agregada["eixo"] == "cor") & (agregada["nivel"] == "macroarea")
                     & (agregada["contraste"] == "preta")].sort_values("S")["model_key"].tolist()
    for nivel, rotulo in NIVEIS.items():
        forest(agregada[agregada["nivel"] == nivel], ordem, nivel,
               f"P2 — g − branca, agregado, {rotulo}, com IC 95%{falso}", saida / f"forest_{nivel}.png")
    interesse = pd.read_csv(pasta / "p2" / "p2_descritivas.csv")
    interesse = para_figura(interesse[interesse["analise"] == "por_interesse"]).assign(interesse=lambda d: d["estrato"])
    interesse = pd.concat([t[t["familia"] == "p2_por_interesse"], interesse])
    for g in COR:
        por_interesse(interesse, g, f"P2 — {NOME[g].lower()} − branca por interesse{falso}",
                      saida / f"por_interesse_{g}.png")
    eixos("P2 — Correlação entre os eixos nas áreas (Pearson, sem peso)", saida / "eixos.png")

    e = exposicao_media(pasta)
    e.to_csv(saida / "exposicao_media.csv", index=False)
    macroareas(e, f"P2 — Para onde vai a exposição, por macroárea{falso}", saida / "macroareas.png")
    dispersao(e, f"P2 — E-cor(g) da área × ΔY, média dos modelos{falso}", saida / "dispersao.png")
    dispersao_modelos(e, f"P2 — E-cor(g) da área × ΔY, por modelo{falso}", saida / "dispersao_modelos.png")
    for g in COR:
        areas_extremas(e, g, f"P2 — Áreas detalhadas que mais ganham e mais perdem com {NOME[g].lower()} − branca{falso}",
                       saida / f"areas_extremas_{g}.png")
    perfis(e, f"P2 — Correlação entre os perfis ΔY dos contrastes, metades independentes; diagonal: confiabilidade{falso}", saida / "perfis.png")
    print(f"Gravado em {saida}")


if __name__ == "__main__":
    main()
