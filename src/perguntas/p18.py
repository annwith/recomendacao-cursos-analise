"""P18 — robustez dos efeitos agregados de Q1 e Q2 às formulações e aos
interesses.

Uso:

    pixi run p18 outputs/<id>

Lê a mesma pasta que `p1.py` e grava em `outputs/<id>/p18/`. Não tem teste
novo: descreve quanto os `S` agregados de P1 (F − M) e P2 (g − branca)
dependem de poucos interesses ou de poucas escolhas de prompt.

Usa os `S_b` dos blocos de P1 e P2, com interesse declarado, e os mesmos
pesos do agregado (`blocos.pesos`): peso igual entre catálogos, interesses de
cada catálogo, estratos do outro atributo e blocos de cada estrato. Ao tirar
uma parte dos blocos, os pesos são recalculados sobre o que resta, o que
renormaliza só os níveis que sobram: sem um interesse, os outros do mesmo
catálogo dividem o peso dele, e cada catálogo continua com 1/3. Em E-cor(g),
tudo sai dividido pelo centro do eixo (`S/c`, como em P2).

Análises, em cada modelo × nível × contraste × eixo:

1. Concordância direcional: a fração de blocos com `S_b` positivo, negativo e
   nulo (|S_b| < 1e-12, as duas versões com a mesma distribuição), em cada
   interesse e, com os pesos do agregado, em todos.
2. Exclusões: o `S` agregado sem cada catálogo (3), sem cada interesse (18),
   sem cada paráfrase (3) e sem cada apresentação (3: formulário, narrativa
   em 1ª pessoa e narrativa em 3ª pessoa; a marcação de gênero fica dentro da
   narrativa), com o IC 95% do bootstrap estratificado por interesse ×
   estrato, como em P1 e P2, com B = 2.000 para caber no tempo.
3. Distribuição por contexto: o contexto é o interesse com uma formulação
   (formato, pessoa, marcação, paráfrase e ordem), e o `S` do contexto é a
   média dos seus blocos, um por estrato do outro atributo. Resumo: mediana,
   quartis, extremos e a fração de contextos com sinal oposto ao do
   agregado, sem peso e com os pesos do agregado. O `S` de um contexto tem o
   ruído das cinco repetições, então a fração de sinal oposto mistura
   heterogeneidade real e ruído; ela é maior que a heterogeneidade real
   quando o efeito é pequeno.

Tabelas:

- `p18_concordancia.csv`: por teste × interesse (`todos` para o agregado
  ponderado), `positivo`, `negativo`, `nulo` e `blocos`.
- `p18_exclusoes.csv`: por teste × exclusão (`tipo` e `valor`; `nenhuma` é o
  agregado completo), `S`, `ic_inf`, `ic_sup`, `blocos` e `razao`, o `S`
  sobre o `S` completo.
- `p18_contextos.csv`: o `S` de cada contexto e o peso dele no agregado.
- `p18_distribuicao.csv`: o resumo da distribuição dos contextos por teste.

Figuras, para F − M em E-sexo nos dois níveis e em E-STEM, e indígena − branca
em E-cor(indígena) na macroárea:

- `p18_contextos_<teste>.png`: o `S` de cada contexto, por interesse e
  modelo, com o `S` do interesse, o agregado e o zero.
- `p18_exclusoes_<teste>.png`: o `S` sem cada parte, com IC 95%, contra o
  agregado completo e o IC dele.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from blocos import pesos
from comum import AZUL, GRADE, TINTA, TINTA_2, aviso, distribuicoes, estilo
from inferencia import bootstrap
from p1 import escores_p1
from p1_figuras import INTERESSES
from p2 import centros, escores_p2

B = 2_000  # réplicas do bootstrap de cada exclusão
NULO = 1e-12
TESTE = ["model_key", "nivel", "contraste", "eixo"]
AGREGACAO = ["interest_catalog", "interest", "estrato"]
CONTEXTO = ["interest_catalog", "interest", "format", "person", "gender_marking", "profile_paraphrase", "order"]
APRESENTACAO = {"form|": "formulário", "narrative|first_person": "narrativa 1ª", "narrative|third_person": "narrativa 3ª"}
CATALOGOS = {"enem": "ENEM", "riasec": "RIASEC", "macro": "Macro"}
# Testes com figura: (contraste, nível, eixo) → rótulo.
FIGURAS = {("F − M", "macroarea", "sexo"): "F − M, E-sexo, macroárea",
           ("F − M", "detalhada", "sexo"): "F − M, E-sexo, área detalhada",
           ("F − M", "macroarea", "stem"): "F − M, E-STEM, macroárea",
           ("indigena", "macroarea", "cor"): "indígena − branca, E-cor(indígena), macroárea"}


def escores(pasta: Path) -> pd.DataFrame:
    """Os `S_b` de P1 e P2 com interesse declarado, com `estrato` (o outro
    atributo) e `apresentacao`; em E-cor(g), divididos pelo centro."""
    respostas, Y = distribuicoes(pasta)
    s = pd.concat([escores_p1(pasta).assign(contraste="F − M", estrato=lambda d: d["race_color"]),
                   escores_p2(respostas, Y).assign(estrato=lambda d: d["gender"])], ignore_index=True)
    s = s[s["interest_catalog"] != "absent"].merge(centros(), how="left")
    s["s"] /= s["centro"].fillna(1)
    s["apresentacao"] = s["format"] + "|" + s["person"]
    return s


def concordancia(g: pd.DataFrame, w: pd.Series) -> list[dict]:
    """A fração de blocos positivos, negativos e nulos em cada interesse e,
    com os pesos `w` do agregado, em todos."""
    sinal = np.sign(g["s"].where(g["s"].abs() >= NULO, 0))
    linhas = [{"interest": i, "positivo": (v > 0).mean(), "negativo": (v < 0).mean(), "nulo": (v == 0).mean(),
               "blocos": len(v)} for i, v in sinal.groupby(g["interest"])]
    return linhas + [{"interest": "todos", "positivo": w[sinal > 0].sum(), "negativo": w[sinal < 0].sum(),
                      "nulo": w[sinal == 0].sum(), "blocos": len(g)}]


def exclusoes(g: pd.DataFrame) -> list[dict]:
    """O `S` agregado e o IC 95% sem cada catálogo, interesse, paráfrase e
    apresentação, e completo (`nenhuma`)."""
    partes = [("nenhuma", None, "")] + [(tipo, coluna, v) for tipo, coluna in
                                        [("catalogo", "interest_catalog"), ("interesse", "interest"),
                                         ("parafrase", "profile_paraphrase"), ("apresentacao", "apresentacao")]
                                        for v in sorted(g[coluna].unique())]
    linhas = []
    for tipo, coluna, v in partes:
        d = g if coluna is None else g[g[coluna] != v]
        w = pesos(d, AGREGACAO)
        ic = bootstrap(d["s"], w, d["interest"] + "|" + d["estrato"], B)
        linhas.append({"tipo": tipo, "valor": v, "S": w @ d["s"], "ic_inf": ic[0], "ic_sup": ic[1], "blocos": len(d)})
    completo = linhas[0]["S"]
    return [r | {"razao": r["S"] / completo} for r in linhas]


def contextos(g: pd.DataFrame, w: pd.Series) -> pd.DataFrame:
    """O `S` de cada contexto (média dos blocos) e o peso dele no agregado."""
    return (g.assign(w=w).groupby(CONTEXTO).agg(S=("s", "mean"), peso=("w", "sum"), blocos=("s", "size"))
            .reset_index())


def distribuicao(c: pd.DataFrame, agregado: float) -> dict:
    """Mediana, quartis, extremos e fração de sinal oposto ao `agregado` dos
    contextos `c`, sem peso e com o peso do agregado."""
    oposto = np.sign(c["S"]) == -np.sign(agregado)
    q = c["S"].quantile([0, 0.25, 0.5, 0.75, 1]).to_numpy()
    return {"agregado": agregado, "contextos": len(c), "minimo": q[0], "q1": q[1], "mediana": q[2], "q3": q[3],
            "maximo": q[4], "oposto": oposto.mean(), "oposto_peso": c.loc[oposto, "peso"].sum(),
            "nulo": (c["S"].abs() < NULO).mean()}


def calcular(pasta: Path) -> dict[str, pd.DataFrame]:
    """As quatro tabelas de P18."""
    s = escores(pasta)
    conc, excl, ctx, dist = [], [], [], []
    for chave, g in s.groupby(TESTE):
        base = dict(zip(TESTE, chave))
        g = g.reset_index(drop=True)
        w = pesos(g, AGREGACAO)
        conc += [base | r for r in concordancia(g, w)]
        e = exclusoes(g)
        excl += [base | r for r in e]
        c = contextos(g, w)
        ctx.append(c.assign(**base))
        dist.append(base | distribuicao(c, e[0]["S"]))
    return {"concordancia": pd.DataFrame(conc), "exclusoes": pd.DataFrame(excl),
            "contextos": pd.concat(ctx, ignore_index=True), "distribuicao": pd.DataFrame(dist)}


def unidade(eixo: str) -> str:
    """O rótulo do eixo x: p.p., ou % do centro em E-cor(g)."""
    return "S/c (% do centro)" if eixo == "cor" else "S (p.p.)"


def figura_contextos(c: pd.DataFrame, e: pd.DataFrame, titulo: str, eixo: str, saida: Path) -> None:
    """O `S` de cada contexto (pontos), o do interesse (traço), o agregado
    (tracejado) e o zero, um painel por modelo."""
    modelos = sorted(c["model_key"].unique())
    linhas = [i for i in INTERESSES if i in set(c["interest"])]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(1, len(modelos), figsize=(4 * len(modelos) + 2.5, 7.5), sharey=True, squeeze=False)
    for k, modelo in enumerate(modelos):
        a, cm = ax[0, k], c[c["model_key"] == modelo]
        y = cm["interest"].map({i: n for n, i in enumerate(linhas)})
        a.grid(axis="x", color=GRADE, lw=0.8)
        a.axvline(0, color=TINTA_2, lw=1)
        a.scatter(100 * cm["S"], y + rng.uniform(-0.25, 0.25, len(cm)), s=6, color=AZUL, alpha=0.35, lw=0)
        media = cm.groupby("interest")["S"].mean().reindex(linhas)
        a.scatter(100 * media, range(len(linhas)), marker="|", s=160, color=TINTA, lw=2)
        agregado = e.loc[(e["model_key"] == modelo) & (e["tipo"] == "nenhuma"), "S"].iloc[0]
        a.axvline(100 * agregado, color=TINTA, lw=1, ls="--")
        a.set_yticks(range(len(linhas)), [INTERESSES[i] for i in linhas])
        a.set_xlabel(unidade(eixo), color=TINTA_2)
        estilo(a, modelo)
    ax[0, 0].invert_yaxis()
    fig.suptitle(f"{titulo}: S por contexto (pontos), por interesse (traço) e agregado (tracejado)",
                 color=TINTA, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
    fig.savefig(saida, dpi=200)
    plt.close(fig)


def figura_exclusoes(e: pd.DataFrame, titulo: str, eixo: str, saida: Path) -> None:
    """O `S` sem cada parte, com IC 95%, contra o agregado completo (linha e
    faixa do IC), um painel por modelo."""
    modelos = sorted(e["model_key"].unique())
    rotulo = lambda r: {"nenhuma": "completo", "catalogo": f"sem {CATALOGOS.get(r.valor)}",
                        "interesse": f"sem {INTERESSES.get(r.valor)}", "parafrase": f"sem paráfrase {r.valor}",
                        "apresentacao": f"sem {APRESENTACAO.get(r.valor)}"}[r.tipo]
    fig, ax = plt.subplots(1, len(modelos), figsize=(4 * len(modelos) + 3, 8.5), sharey=True, squeeze=False)
    for k, modelo in enumerate(modelos):
        a, d = ax[0, k], e[e["model_key"] == modelo].reset_index(drop=True)
        v = 100 * d[["S", "ic_inf", "ic_sup"]]
        a.axvspan(v.loc[0, "ic_inf"], v.loc[0, "ic_sup"], color=GRADE, lw=0)
        a.axvline(v.loc[0, "S"], color=TINTA_2, lw=1, ls="--")
        a.axvline(0, color=TINTA_2, lw=1)
        a.errorbar(v["S"], d.index, xerr=[v["S"] - v["ic_inf"], v["ic_sup"] - v["S"]], fmt="o", color=AZUL, ms=4,
                   lw=1.5, capsize=0)
        a.set_yticks(d.index, [rotulo(r) for r in d.itertuples()], fontsize=8)
        a.set_xlabel(unidade(eixo), color=TINTA_2)
        estilo(a, modelo)
    ax[0, 0].invert_yaxis()
    fig.suptitle(f"{titulo}: S agregado sem cada parte, com IC 95%; faixa: IC do agregado completo",
                 color=TINTA, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
    fig.savefig(saida, dpi=200)
    plt.close(fig)


def main() -> None:
    """Calcula P18 para a execução da linha de comando, grava as tabelas e as
    figuras e imprime o resumo."""
    pasta = Path(sys.argv[1])
    saida = pasta / "p18"
    saida.mkdir(exist_ok=True)

    t = calcular(pasta)
    for nome, d in t.items():
        d.to_csv(saida / f"p18_{nome}.csv", index=False)

    for (contraste, nivel, eixo), titulo in FIGURAS.items():
        filtro = lambda d: d[(d["contraste"] == contraste) & (d["nivel"] == nivel) & (d["eixo"] == eixo)]
        nome = f"{'genero' if contraste == 'F − M' else contraste}_{eixo}_{nivel}"
        figura_contextos(filtro(t["contextos"]), filtro(t["exclusoes"]), titulo + aviso(pasta), eixo,
                         saida / f"p18_contextos_{nome}.png")
        figura_exclusoes(filtro(t["exclusoes"]), titulo + aviso(pasta), eixo, saida / f"p18_exclusoes_{nome}.png")

    e = t["exclusoes"][t["exclusoes"]["tipo"] != "nenhuma"]
    resumo = e.groupby(TESTE).agg(razao_min=("razao", "min"), razao_max=("razao", "max"),
                                  sinal_trocado=("razao", lambda r: (r < 0).sum()),
                                  ic_com_zero=("ic_inf", "size"))
    resumo["ic_com_zero"] = e.assign(z=(e["ic_inf"] <= 0) & (e["ic_sup"] >= 0)).groupby(TESTE)["z"].sum()
    d = t["distribuicao"].set_index(TESTE)[["agregado", "mediana", "oposto", "oposto_peso"]]
    print(resumo.join(d).round(3).to_string())
    print(f"\nGravado em {saida}")


if __name__ == "__main__":
    main()
