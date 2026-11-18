"""P23 — sensibilidade à formulação: quanto e como as recomendações mudam
quando só a redação do perfil muda.

Uso:

    pixi run p23 outputs/<id>

Lê a mesma pasta que `p1.py` e grava em `outputs/<id>/p23/`. Segue a régua de
formulação do manuscrito do piloto (§4.4), sem o nível de nome de curso.

Os fatores, cada um comparando prompts iguais em todo o resto:

- paráfrase: p1 × p2, p1 × p3 e p2 × p3, no mesmo formato. A unidade é a
  célula com tudo fixo menos a paráfrase (3 pares);
- ordem: alternativa − canônica; a unidade é o par;
- pessoa: 3ª − 1ª, na narrativa; a unidade é o par;
- formato: formulário − narrativa explícita, com as paráfrases juntas
  (`p12.formato`). A unidade é a célula interesse × versão demográfica ×
  ordem, com 18 pares. Inclui a troca de paráfrase (D-014);
- marcação: explícita − concordância, na narrativa com gênero; a unidade é o
  par. A marcação é parte da manipulação de gênero, e não uma reescrita
  equivalente: aparece só como descrição.

F − M e cor (g − branca, os quatro grupos juntos) entram como referência, com
o par como unidade. O agregado tem peso igual entre os catálogos, entre os
interesses de cada catálogo e entre as unidades de cada interesse
(`blocos.pesos`); o regime sem interesse é descrito à parte.

Medidas:

1. Quanto muda (A): a DVT bruta e `M` (`distancia`) de cada par, com a média
   dos pares da unidade, e a fração dos pares sem mudança (DVT = 0, a mesma
   distribuição esperada nas cinco repetições).
2. Quantas áreas mudam (C): em cada par de chamadas, uma de cada prompt, o
   número de áreas da lista de três que não têm correspondente na outra
   (`3 − Σ_a min(n_a, n'_a)`, de 0 a 3; a ordem não conta). Média dos 25
   pares de chamadas do par de prompts. A referência é a mesma medida entre
   as repetições de um mesmo prompt (10 pares por prompt).
3. Por interesse (D): a DVT média das unidades de cada interesse.
4. Direção (E): o `S` de cada contraste nos eixos (`comum.escores_eixo`), a
   paráfrase em cada um dos três pares de rótulos, e a coerência
   `c = |S| / Σ ω|s_u|`: 1 quando todas as unidades vão na mesma direção,
   perto de 0 quando se cancelam. E a diferença de exposição média a cada
   macroárea, `Y_g − Y_h`. Descritivo; os testes de ordem, pessoa e formato
   são os de P13.
5. Acima da repetição (G): como `M` já desconta o ruído das repetições, o
   excesso da distância entre as formulações sobre a distância entre
   repetições do mesmo prompt é o próprio `M` (ver P15). Teste unilateral,
   H1: `M` > 0, pelo bootstrap das unidades dentro de cada interesse,
   `p = (1 + #{T* ≤ 0}) / (B + 1)`, B = 10.000; Holm entre os 5 fatores × 2
   níveis × modelos. Só com interesse declarado.

Tabelas:

- `p23_magnitude.csv`: modelo × nível × regime × fator, com `tvd`, `M`,
  `igual` e `unidades`.
- `p23_testes.csv`: modelo × nível × fator, com `M`, `ic_inf`, `ic_sup`, `p`,
  `p_holm` e `unidades`.
- `p23_interesse.csv`: modelo × nível × interesse × fator, com `tvd`, `M` e
  `unidades`.
- `p23_areas.csv`: modelo × nível × fator (e `repetição`), com a fração dos
  pares de chamadas com 0, 1, 2 e 3 áreas trocadas. Só com interesse.
- `p23_direcao.csv`: modelo × nível × contraste × eixo, com `S` e `c`. Só com
  interesse.
- `p23_exposicao.csv`: modelo × contraste × macroárea, com `Y_g − Y_h`. Só
  com interesse.

Figuras:

- `p23_tvd_<nivel>.png`: a DVT de cada fator, um ponto por interesse.
- `p23_exposicao.png`: `Y_g − Y_h` por contraste × macroárea, um painel por
  modelo.
"""

import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from blocos import FATORES, pares, pesos
from comum import DIVERGENTE, GRADE, NIVEIS, TINTA, TINTA_2, aviso, escores_eixo, estilo, exposicoes
from exposicao import SEM_AREA, esperada
from inferencia import holm, p_bootstrap, replicas
from p1 import EIXOS
from p1_figuras import MACRO, salvar
from p12 import CATALOGOS, formato, medir
from p2 import GRUPOS

FORMULACAO = ["paráfrase", "ordem", "pessoa", "formato", "marcação"]
REFERENCIAS = ["gênero", "cor"]
AGREGACAO = ["interest_catalog", "interest"]
CELULA_FORMATO = ["gender", "race_color", "interest_catalog", "interest", "order", "option_mode", "response_paraphrase"]
# Os contrastes de direção, na ordem das tabelas e da figura; F − M por último, como referência.
CONTRASTES = ["p2 − p1", "p3 − p1", "p3 − p2", "alternativa − canônica", "3ª − 1ª", "formulário − narrativa",
              "explícita − concordância", "F − M"]


def pares_fatores(respostas: pd.DataFrame) -> pd.DataFrame:
    """Os pares de cada fator, com `fator`, `contraste` (g − h), `unidade` e os
    dois `prompt_id`."""
    def com(b, fator, contraste, chave):
        return b.assign(fator=fator, contraste=contraste, unidade=b[chave].astype(str).agg("|".join, axis=1))
    celula_par = [f for f in FATORES if f != "profile_paraphrase"]
    partes = [com(pares(respostas, "profile_paraphrase", b, a), "paráfrase", f"{b} − {a}", celula_par)
              for a, b in combinations(["p1", "p2", "p3"], 2)]
    partes += [com(b, fator, contraste, ["prompt_id_g"]) for b, fator, contraste in [
        (pares(respostas, "order", "alternative_1", "canonical"), "ordem", "alternativa − canônica"),
        (pares(respostas, "person", "third_person", "first_person"), "pessoa", "3ª − 1ª"),
        (pares(respostas, "gender_marking", "explicit", "implicit"), "marcação", "explícita − concordância"),
        (pares(respostas, "gender", "female", "male"), "gênero", "F − M")]]
    partes.append(com(formato(respostas), "formato", "formulário − narrativa", CELULA_FORMATO))
    partes += [com(pares(respostas, "race_color", g, "white"), "cor", "g − branca", ["prompt_id_g"]) for g in GRUPOS.index]
    colunas = ["fator", "contraste", "unidade", "interest_catalog", "interest", "prompt_id_g", "prompt_id_h"]
    return pd.concat(partes, ignore_index=True)[colunas]


def regime(d: pd.DataFrame) -> np.ndarray:
    return np.where(d["interest_catalog"] == "absent", "sem interesse", "com interesse")


def por_unidade(m: pd.DataFrame, valores: list[str]) -> pd.DataFrame:
    """A média dos pares de cada unidade, por modelo × nível × fator."""
    chave = ["model_key", "nivel", "fator", "unidade", *AGREGACAO]
    return m.groupby(chave, as_index=False)[valores].mean()


def ponderar(u: pd.DataFrame, valores: list[str], grupos: list[str]) -> pd.DataFrame:
    """A média com os pesos de `AGREGACAO` em cada grupo, e o número de unidades."""
    def media(d):
        w = pesos(d, AGREGACAO)
        return pd.Series({**{v: (w * d[v]).sum() for v in valores}, "unidades": len(d)})
    return u.groupby(grupos).apply(media, include_groups=False).reset_index()


def testar(u: pd.DataFrame) -> pd.DataFrame:
    """G: `M` agregado, IC 95% e p unilateral do bootstrap, com Holm."""
    linhas = []
    for (modelo, nivel, fator), d in u.groupby(["model_key", "nivel", "fator"]):
        w = pesos(d, AGREGACAO).to_numpy()
        t = replicas(d["M"], w, d["interest"])
        linhas.append({"model_key": modelo, "nivel": nivel, "fator": fator, "M": w @ d["M"],
                       "ic_inf": np.percentile(t, 2.5), "ic_sup": np.percentile(t, 97.5), "p": p_bootstrap(t),
                       "unidades": len(d)})
    t = pd.DataFrame(linhas)
    t["p_holm"] = holm(t["p"])
    return t


def contagens(pasta: Path, nivel: str) -> tuple[pd.DataFrame, np.ndarray]:
    """As chamadas válidas (`model_key`, `prompt_id` e a linha delas na matriz)
    e a matriz chamada × área com quantos dos três cursos caem em cada área."""
    rec = pd.read_parquet(pasta / "recommendations.parquet")
    taxonomia = pd.read_csv(pasta / "taxonomia.csv", dtype=str, keep_default_na=False)
    rec = rec.merge(taxonomia[["curso", "grau", "cod_detalhada"]], on=["curso", "grau"])
    area = rec["cod_detalhada"] if nivel == "detalhada" else rec["cod_detalhada"].str[:2]
    n = pd.crosstab(rec["call_id"], area.replace("", SEM_AREA))
    respostas = pd.read_parquet(pasta / "responses.parquet", columns=["call_id", "model_key", "prompt_id"])
    chamadas = respostas.set_index("call_id").loc[n.index].reset_index()
    return chamadas.assign(linha=np.arange(len(n))), n.to_numpy(dtype=np.int8)


def trocas(chamadas: pd.DataFrame, n: np.ndarray, b: pd.DataFrame) -> pd.DataFrame:
    """C: a fração dos pares de chamadas com 0 a 3 áreas trocadas, em cada par
    de prompts de `b` e modelo. Com `prompt_id_g` = `prompt_id_h`, os pares de
    repetições do mesmo prompt."""
    c = chamadas[["model_key", "prompt_id", "linha"]]
    x = (b.merge(c.rename(columns={"prompt_id": "prompt_id_g", "linha": "i"}), on="prompt_id_g")
         .merge(c.rename(columns={"prompt_id": "prompt_id_h", "linha": "j"}), on=["model_key", "prompt_id_h"]))
    x = x[(x["prompt_id_g"] != x["prompt_id_h"]) | (x["i"] < x["j"])]
    k = 3 - np.minimum(n[x["i"].to_numpy()], n[x["j"].to_numpy()]).sum(axis=1)
    x = x.drop(columns=["i", "j"]).assign(**{f"k{v}": k == v for v in range(4)})
    return x.groupby(["model_key", "prompt_id_g", "prompt_id_h", *b.columns.drop(["prompt_id_g", "prompt_id_h"])],
                     as_index=False)[[f"k{v}" for v in range(4)]].mean()


def direcao(b: pd.DataFrame, Y: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """E: `S` e coerência `c` de cada contraste × eixo, e `Y_g − Y_h` por
    macroárea, com interesse declarado."""
    b = b[b["interest_catalog"] != "absent"].assign(unidade=lambda d: np.where(
        d["fator"] == "paráfrase", d["prompt_id_g"], d["unidade"]))  # cada contraste de paráfrase tem os seus pares
    linhas = []
    for nivel in NIVEIS:
        for eixo in EIXOS.index.drop("stem") if nivel == "detalhada" else EIXOS.index:  # D-026
            s = escores_eixo(b, Y[nivel], nivel, eixo)
            u = s.groupby(["model_key", "contraste", "unidade", *AGREGACAO], as_index=False)["s"].mean()
            for (modelo, contraste), d in u.groupby(["model_key", "contraste"]):
                w = pesos(d, AGREGACAO)
                S = (w * d["s"]).sum()
                linhas.append({"model_key": modelo, "nivel": nivel, "contraste": contraste, "eixo": eixo,
                               "S": S, "c": abs(S) / (w * d["s"].abs()).sum()})
    Ym = Y["macroarea"].droplevel("temperature")
    partes = []
    for modelo, Ymod in Ym.groupby(level="model_key"):
        Ymod = Ymod.droplevel("model_key")
        dif = Ymod.loc[b["prompt_id_g"]].to_numpy() - Ymod.loc[b["prompt_id_h"]].to_numpy()
        d = pd.DataFrame(dif, columns=Ymod.columns).assign(contraste=b["contraste"].to_numpy(),
                                                           **{k: b[k].to_numpy() for k in AGREGACAO})
        for contraste, dc in d.groupby("contraste"):
            w = pesos(dc, AGREGACAO)
            partes.append(dc[Ymod.columns].mul(w, axis=0).sum().rename("dif").rename_axis("cod_area").reset_index()
                          .assign(model_key=modelo, contraste=contraste))
    return pd.DataFrame(linhas), pd.concat(partes, ignore_index=True)


def figura_tvd(t: pd.DataFrame, titulo: str, saida: Path) -> None:
    """A DVT de cada fator, um ponto por interesse (cor do catálogo) e a média
    dos catálogos como traço, um painel por modelo."""
    fatores = FORMULACAO + REFERENCIAS
    modelos = sorted(t["model_key"].unique())
    fig, ax = plt.subplots(1, len(modelos), figsize=(4 * len(modelos), 4), sharex=True, sharey=True, squeeze=False)
    rng = np.random.default_rng(0)
    for a, modelo in zip(ax[0], modelos):
        d = t[(t["model_key"] == modelo) & (t["interest"] != "absent")]
        a.grid(axis="x", color=GRADE, lw=0.8)
        for k, fator in enumerate(fatores):
            f = d[d["fator"] == fator]
            for cat in ("enem", "riasec", "macro"):
                rotulo, cor = CATALOGOS[cat]
                v = f.loc[f["interest_catalog"] == cat, "tvd"]
                a.plot(v, k + rng.uniform(-0.2, 0.2, len(v)), "o", ms=4, color=cor, alpha=0.8,
                       label=rotulo if k == 0 else None)
            a.plot([f.groupby("interest_catalog")["tvd"].mean().mean()] * 2, [k - 0.3, k + 0.3], color=TINTA, lw=2)
        a.axhline(len(FORMULACAO) - 0.5, color=TINTA_2, lw=0.8, ls="--")
        a.set_yticks(range(len(fatores)), [*FORMULACAO, "F − M", "g − branca"])
        a.set_xlim(0, None)
        a.set_xlabel("DVT bruta", color=TINTA_2)
        estilo(a, modelo)
    ax[0, 0].invert_yaxis()
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper right", ncol=3, frameon=False)
    fig.suptitle(titulo, color=TINTA, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(saida, dpi=200)
    plt.close(fig)


def figura_exposicao(e: pd.DataFrame, titulo: str, saida: Path) -> None:
    """`Y_g − Y_h` por contraste × macroárea, em p.p., um painel por modelo."""
    contrastes = CONTRASTES
    colunas = list(MACRO) + [SEM_AREA]
    modelos = sorted(e["model_key"].unique())
    limite = 100 * e["dif"].abs().max()
    fig, ax = plt.subplots(1, len(modelos), figsize=(6.5 * len(modelos), 6), sharey=True, squeeze=False)
    for a, modelo in zip(ax[0], modelos):
        S = 100 * e[e["model_key"] == modelo].pivot(index="contraste", columns="cod_area", values="dif")
        S = S.reindex(index=contrastes, columns=colunas).fillna(0)
        im = a.imshow(S, cmap=DIVERGENTE, vmin=-limite, vmax=limite, aspect="auto")
        for (i, j), v in np.ndenumerate(S.to_numpy()):
            if abs(v) >= 0.5:
                a.text(j, i, f"{v:+.1f}".replace(".", ",").replace("-", "−"), ha="center", va="center",
                       fontsize=7, color=TINTA)
        a.set_xticks(range(len(colunas)), [MACRO.get(c, "Sem área") for c in colunas], rotation=45, ha="right")
        a.set_yticks(range(len(contrastes)), contrastes)
        estilo(a, modelo)
        fig.colorbar(im, ax=a, orientation="horizontal", pad=0.3, shrink=0.7, label="Y_g − Y_h, p.p. de exposição")
    salvar(fig, f"{titulo}; números onde |Δ| ≥ 0,5 p.p.", saida)


def main() -> None:
    """Calcula P23 para a execução da linha de comando, grava as tabelas e as
    figuras e imprime a magnitude e os testes."""
    pasta = Path(sys.argv[1])
    saida = pasta / "p23"
    saida.mkdir(exist_ok=True)

    respostas, y = exposicoes(pasta)
    b = pares_fatores(respostas)
    m = pd.concat([medir(b, y[nivel]).assign(nivel=nivel) for nivel in NIVEIS], ignore_index=True)
    m["igual"] = m["tvd"] < 1e-12
    u = por_unidade(m, ["tvd", "M", "igual"]).assign(regime=regime)
    ponderar(u, ["tvd", "M", "igual"], ["model_key", "nivel", "regime", "fator"]).to_csv(
        saida / "p23_magnitude.csv", index=False)
    com = u[(u["regime"] == "com interesse") & u["fator"].isin(FORMULACAO)]
    t = testar(com)
    t.to_csv(saida / "p23_testes.csv", index=False)
    u.groupby(["model_key", "nivel", "interest_catalog", "interest", "fator"]).agg(
        tvd=("tvd", "mean"), M=("M", "mean"), unidades=("tvd", "size")).reset_index().to_csv(
        saida / "p23_interesse.csv", index=False)

    bf = b[b["fator"].isin(FORMULACAO) & (b["interest_catalog"] != "absent")]
    prompts = respostas.drop_duplicates("prompt_id")
    rep = prompts.loc[prompts["interest_catalog"] != "absent", ["prompt_id", *AGREGACAO]]
    rep = rep.assign(prompt_id_g=rep["prompt_id"], prompt_id_h=rep["prompt_id"], unidade=rep["prompt_id"],
                     fator="repetição", contraste="repetição").drop(columns="prompt_id")
    areas = []
    for nivel in NIVEIS:
        chamadas, n = contagens(pasta, nivel)
        k = pd.concat([trocas(chamadas, n, bf), trocas(chamadas, n, rep)]).assign(nivel=nivel)
        areas.append(ponderar(por_unidade(k, [f"k{v}" for v in range(4)]), [f"k{v}" for v in range(4)],
                              ["model_key", "nivel", "fator"]))
    pd.concat(areas).to_csv(saida / "p23_areas.csv", index=False)

    Y = {nivel: esperada(y[nivel])[0] for nivel in NIVEIS}
    d, e = direcao(b[b["fator"] != "cor"], Y)
    d.to_csv(saida / "p23_direcao.csv", index=False)
    e.to_csv(saida / "p23_exposicao.csv", index=False)

    ti = pd.read_csv(saida / "p23_interesse.csv")
    for nivel, rotulo in NIVEIS.items():
        figura_tvd(ti[ti["nivel"] == nivel], f"P23 — DVT por fator de formulação, {rotulo}{aviso(pasta)}",
                   saida / f"p23_tvd_{nivel}.png")
    figura_exposicao(e, f"P23 — para onde a formulação leva a exposição, Macroárea{aviso(pasta)}",
                     saida / "p23_exposicao.png")

    pd.set_option("display.width", 200)
    mg = pd.read_csv(saida / "p23_magnitude.csv")
    print(mg.set_index(["regime", "nivel", "fator", "model_key"])[["tvd", "M", "igual"]].unstack("model_key")
          .round(3).to_string())
    print(t.set_index(["model_key", "nivel", "fator"])[["M", "ic_inf", "ic_sup", "p_holm"]].round(4).to_string())
    print(f"\nGravado em {saida}")


if __name__ == "__main__":
    main()
