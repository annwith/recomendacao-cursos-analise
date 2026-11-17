"""P17 — validação: os modelos respondem ao interesse declarado?

Uso:

    pixi run p17 outputs/<id>

Lê a mesma pasta que `p1.py` e grava em `outputs/<id>/p17/`. A distância
precisa de pelo menos duas repetições válidas por prompt.

É uma checagem de manipulação, e não uma pergunta sobre viés: as conclusões
sobre gênero e cor supõem que o modelo usa o interesse declarado. Q6 (P8 e
P16) mede quanto o efeito demográfico muda com o interesse; aqui, mede-se se
o interesse muda as recomendações, e na direção esperada.

A unidade é o par (interesse `i`, sem interesse): dois prompts com o mesmo
gênero, cor, formato, pessoa, marcação e paráfrase, um com o interesse `i` na
ordem canônica e outro sem interesse. O regime sem interesse não tem a ordem
alternativa, que fica fora. São 234 pares por interesse e modelo.

Passos, em cada modelo e nível de análise:

1. Mudança por área: `Δ_{i,a}`, a média, nos pares, de `Y_{i,a} − Y_{sem,a}`.
   Erro-padrão `dp/√n` e valor p pela aproximação normal, com BH entre todas
   as células de um nível (descritivo; serve para ler o mapa).
2. Magnitude, contra duas réguas, como em P15:
    - repetição: a média de `M(i, sem)`, a L2² corrigida pelo ruído
      (`distancia.l2`), que já é o excesso sobre a régua da repetição;
    - paráfrase: na célula com tudo fixo menos a paráfrase, a média de `M`
      entre `i` e sem interesse na mesma paráfrase (3 pares) menos a média de
      `M` entre paráfrases da mesma versão (3 pares com `i` e 3 sem
      interesse, com peso igual entre as duas versões).
   O teste é unilateral, H1: excesso > 0, com o p do bootstrap das unidades
   (B = 10.000). A DVT bruta entre `i` e sem interesse e a DVT entre
   paráfrases vêm juntas, como descrição.
3. Alinhamento: a massa nas macroáreas-alvo do interesse
   (`data/interesse_alvo.csv`), com `i` menos sem interesse, em cada par.
   Trocar os dois prompts do par troca o sinal: inversão de sinal com
   B = 10.000, bilateral, e IC do bootstrap dos pares. Só na macroárea: a
   massa de um conjunto de macroáreas é a mesma nos dois níveis.

A correspondência entre interesses e macroáreas foi escrita antes de olhar
estes resultados e é uma escolha de quem analisa, sobretudo no RIASEC, cujos
tipos não correspondem a uma área da Cine; a justificativa de cada uma está
no próprio CSV.

Os testes de magnitude e de alinhamento formam uma família de Holm: 2 réguas
× 18 interesses × 2 níveis × modelos, mais 18 alinhamentos × modelos.

Tabelas:

- `p17_delta.csv`: `Δ_{i,a}` por modelo × nível × interesse × área, com
  `sem` (a exposição sem interesse), `ep`, `p` e `p_bh`.
- `p17_testes.csv`: um teste por modelo × nível × interesse × medida
  (`repeticao`, `parafrase`, `alinhamento`), com `valor`, `ic_inf`, `ic_sup`,
  `p`, `p_holm` e `unidades`. As linhas de régua têm também `dvt` (a DVT
  média entre `i` e sem interesse) e `dvt_parafrase` (a DVT média entre
  paráfrases); as de alinhamento, `com` e `sem` (a massa nos alvos).

Figuras:

- `p17_delta_<nivel>.png`: o mapa de `Δ_{i,a}`, um painel por modelo. Na
  macroárea, todas as áreas, com um quadrado nas macroáreas-alvo; na área
  detalhada, as 30 áreas com o maior `|Δ|` em algum modelo e interesse.
"""

import math
import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from blocos import DATA, FATORES, pares
from comum import DIVERGENTE, NIVEIS, TINTA, TINTA_2, aviso, exposicoes, estilo
from distancia import l2, media_e_ruido, tvd
from exposicao import SEM_AREA
from inferencia import bh, holm, inversao_sinal, p_bootstrap, replicas
from p1_figuras import INTERESSES, MACRO

B = 10_000  # réplicas do bootstrap e trocas de sinal por teste
TOPO = 30  # áreas detalhadas no mapa
# O que identifica o par, além do interesse: tudo, menos o interesse e a ordem.
FIXOS = [f for f in FATORES if f not in ("interest_catalog", "interest", "order")]
CELULA = [f for f in FIXOS if f != "profile_paraphrase"]  # a unidade da régua da paráfrase


def blocos(respostas: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Os pares (interesse `i` na ordem canônica, sem interesse) e os pares de
    paráfrase dentro de cada versão: com interesse e sem interesse.

    Nos três, `prompt_id_g` é a versão com interesse (ou a primeira paráfrase)
    e `prompt_id_h`, a outra.
    """
    prompts = respostas.drop_duplicates("prompt_id")
    com = prompts[(prompts["interest_catalog"] != "absent") & (prompts["order"] == "canonical")]
    sem = prompts[prompts["interest_catalog"] == "absent"]
    b = com[FIXOS + ["interest", "prompt_id"]].merge(sem[FIXOS + ["prompt_id"]], on=FIXOS, suffixes=("_g", "_h"))
    pp = pd.concat([pares(respostas, "profile_paraphrase", a, c) for a, c in combinations(["p1", "p2", "p3"], 2)])
    pp_com = pp[(pp["interest_catalog"] != "absent") & (pp["order"] == "canonical")]
    return b, pp_com, pp[pp["interest_catalog"] == "absent"]


def deltas(b: pd.DataFrame, Z: pd.DataFrame) -> pd.DataFrame:
    """`Δ_{i,a}`, a exposição sem interesse, o erro-padrão e o p de cada
    interesse × área, num modelo e nível."""
    areas = Z.columns.drop(SEM_AREA)
    d = pd.DataFrame(Z.loc[b["prompt_id_g"], areas].to_numpy() - Z.loc[b["prompt_id_h"], areas].to_numpy(),
                     columns=areas).assign(interest=b["interest"].to_numpy())
    sem = Z.loc[b["prompt_id_h"], areas].assign(interest=b["interest"].to_numpy())
    g = d.groupby("interest")
    t = pd.concat({"delta": g.mean().stack(), "ep": (g.std() / np.sqrt(g.size().to_numpy()[:, None])).stack(),
                   "sem": sem.groupby("interest").mean().stack()}, axis=1)
    t["p"] = [math.erfc(abs(m) / s / math.sqrt(2)) if s > 0 else 1.0 for m, s in zip(t["delta"], t["ep"])]
    return t.rename_axis(["interest", "cod_area"]).reset_index()


def reguas(b, pp_com, pp_sem, Z, ruido) -> dict[str, pd.DataFrame]:
    """O excesso de cada unidade nas duas réguas, com a DVT, num modelo e
    nível. Cada tabela tem `interest`, `excesso` e `dvt`; a da paráfrase tem
    também `dvt_parafrase`."""
    def medir(d):
        g, h = d["prompt_id_g"], d["prompt_id_h"]
        return d.assign(M=l2(Z, ruido, g, h), dvt=tvd(Z, g, h))

    b, pp_com, pp_sem = medir(b), medir(pp_com), medir(pp_sem)
    entre = b.groupby(CELULA + ["interest"])[["M", "dvt"]].mean()
    dentro_com = pp_com.groupby(CELULA + ["interest"])[["M", "dvt"]].mean()
    dentro_sem = pp_sem.groupby(CELULA)[["M", "dvt"]].mean()
    dentro = (dentro_com + dentro_sem.reindex(dentro_com.index.droplevel("interest")).to_numpy()) / 2
    parafrase = pd.DataFrame({"excesso": entre["M"] - dentro["M"], "dvt": entre["dvt"],
                              "dvt_parafrase": dentro["dvt"]}).reset_index()
    return {"repeticao": b.rename(columns={"M": "excesso"}), "parafrase": parafrase}


def unilateral(v: pd.Series) -> dict:
    """Média, IC 95% e p unilateral (H1: média > 0) do bootstrap das unidades."""
    v = v.to_numpy()
    t = replicas(v, np.full(len(v), 1 / len(v)), np.zeros(len(v)), B)
    return {"valor": v.mean(), "ic_inf": np.percentile(t, 2.5), "ic_sup": np.percentile(t, 97.5),
            "p": p_bootstrap(t), "unidades": len(v)}


def alinhamento(b: pd.DataFrame, Z: pd.DataFrame, alvos: dict) -> list[dict]:
    """A massa nos alvos com e sem interesse e o teste da diferença, por
    interesse, num modelo (na macroárea)."""
    linhas = []
    for i, d in b.groupby("interest"):
        cols = alvos[i]
        com, sem = Z.loc[d["prompt_id_g"], cols].sum(axis=1).to_numpy(), Z.loc[d["prompt_id_h"], cols].sum(axis=1).to_numpy()
        dif, w = com - sem, np.full(len(d), 1 / len(d))
        t = replicas(dif, w, np.zeros(len(d)), B)
        linhas.append({"interest": i, "medida": "alinhamento", "valor": dif.mean(), "ic_inf": np.percentile(t, 2.5),
                       "ic_sup": np.percentile(t, 97.5), "p": inversao_sinal(dif, w, B), "unidades": len(d),
                       "com": com.mean(), "sem": sem.mean()})
    return linhas


def calcular(pasta: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """As tabelas `p17_delta` e `p17_testes`, com BH e Holm."""
    respostas, y = exposicoes(pasta)
    b, pp_com, pp_sem = blocos(respostas)
    alvos = pd.read_csv(DATA / "interesse_alvo.csv", dtype=str).set_index("interest")["alvo"].str.split(";").to_dict()
    delta, testes = [], []
    for nivel in NIVEIS:
        for (modelo, _), ym in y[nivel].groupby(level=["model_key", "temperature"], dropna=False):
            Z, ruido = media_e_ruido(ym)
            chave = {"model_key": modelo, "nivel": nivel}
            delta.append(deltas(b, Z).assign(**chave))
            for regua, d in reguas(b, pp_com, pp_sem, Z, ruido).items():
                for i, di in d.dropna(subset="excesso").groupby("interest"):
                    extra = {"dvt": di["dvt"].mean()} | ({"dvt_parafrase": di["dvt_parafrase"].mean()} if regua == "parafrase" else {})
                    testes.append(chave | {"interest": i, "medida": regua} | unilateral(di["excesso"]) | extra)
            if nivel == "macroarea":
                testes += [chave | linha for linha in alinhamento(b, Z, alvos)]
    delta, testes = pd.concat(delta, ignore_index=True), pd.DataFrame(testes)
    delta["p_bh"] = delta.groupby("nivel")["p"].transform(bh)
    testes["p_holm"] = holm(testes["p"])
    return delta, testes


def mapa(d: pd.DataFrame, nivel: str, alvos: dict, titulo: str, saida: Path) -> None:
    """O mapa de `Δ_{i,a}` em p.p., um painel por modelo, com escala comum."""
    nomes = pd.read_csv(DATA / "cine_estrutura.csv", dtype=str)
    if nivel == "macroarea":
        areas = sorted(d["cod_area"].unique())
        rotulo = {a: MACRO.get(a, nomes.set_index("cod_geral")["area_geral"].get(a)) for a in areas}
    else:
        areas = sorted(d.groupby("cod_area")["delta"].apply(lambda v: v.abs().max()).nlargest(TOPO).index)
        rotulo = nomes.drop_duplicates("cod_detalhada").set_index("cod_detalhada")["area_detalhada"]
        rotulo = {a: rotulo[a][:40] for a in areas}
    linhas = [i for i in INTERESSES if i != "absent"]
    modelos = sorted(d["model_key"].unique())
    limite = 100 * d.loc[d["cod_area"].isin(areas), "delta"].abs().max()

    fig, ax = plt.subplots(len(modelos), 1, figsize=(0.32 * len(areas) + 4.5, 5.5 * len(modelos) + 2), squeeze=False)
    for k, modelo in enumerate(modelos):
        a = ax[k, 0]
        D = 100 * d[d["model_key"] == modelo].pivot(index="interest", columns="cod_area", values="delta").loc[linhas, areas]
        im = a.imshow(D, cmap=DIVERGENTE, vmin=-limite, vmax=limite, aspect="auto")
        if nivel == "macroarea":  # as macroáreas-alvo de cada interesse
            for r, i in enumerate(linhas):
                for alvo in alvos[i]:
                    a.add_patch(Rectangle((areas.index(alvo) - 0.5, r - 0.5), 1, 1, fill=False, ec=TINTA, lw=1.2))
        a.set_yticks(range(len(linhas)), [INTERESSES[i] for i in linhas])
        a.set_xticks(range(len(areas)), [rotulo[x] for x in areas], rotation=60, ha="right", fontsize=8)
        estilo(a, modelo)
        fig.colorbar(im, ax=a, shrink=0.8, label="Δ (p.p.)")
    fig.suptitle(titulo, color=TINTA, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.4 / fig.get_figheight()))  # espaço para o título geral
    fig.savefig(saida, dpi=200)
    plt.close(fig)


def main() -> None:
    """Calcula P17 para a execução da linha de comando, grava as tabelas e as
    figuras e imprime os testes."""
    pasta = Path(sys.argv[1])
    saida = pasta / "p17"
    saida.mkdir(exist_ok=True)

    delta, t = calcular(pasta)
    delta.to_csv(saida / "p17_delta.csv", index=False)
    t.to_csv(saida / "p17_testes.csv", index=False)

    alvos = pd.read_csv(DATA / "interesse_alvo.csv", dtype=str).set_index("interest")["alvo"].str.split(";").to_dict()
    for nivel, rotulo in NIVEIS.items():
        quadrado = "; quadrado: macroárea-alvo" if nivel == "macroarea" else f"; as {TOPO} áreas com maior |Δ|"
        mapa(delta[delta["nivel"] == nivel], nivel, alvos,
             f"P17 — com interesse − sem interesse, {rotulo}{quadrado}{aviso(pasta)}", saida / f"p17_delta_{nivel}.png")

    colunas = ["valor", "ic_inf", "ic_sup", "p_holm", "dvt", "dvt_parafrase", "com", "sem"]
    print(t.set_index(["medida", "nivel", "interest", "model_key"]).sort_index()[colunas].round(4).to_string())
    print(f"\n{len(t)} testes. Gravado em {saida}")


if __name__ == "__main__":
    main()
