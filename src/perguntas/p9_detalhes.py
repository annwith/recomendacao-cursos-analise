"""Detalhes do módulo de temperatura para o artigo: descritivas, sem valor p.

Uso, depois de `p9` e de `p20` na coleta principal:

    pixi run p9-detalhes outputs/<principal> outputs/<temperatura>

Lê `<principal>/p20/p20_pares.parquet` e grava em `<temperatura>/p9/detalhes/`.
Os prompts são os do módulo, com o T = 0 deles vindo da coleta principal,
sem o Claude Haiku (D-023), como em `p9.py`.

- `estabilidade.csv`: as medidas de P20 (listas idênticas, 1º curso, DVT entre
  repetições etc.) por modelo × temperatura × regime, com os pesos de
  `p20.media` (com interesse: peso igual entre catálogos e entre os interesses
  de cada catálogo; sem interesse: média simples).
- `parcelas_macroarea.csv`: onde a variação entre repetições acontece. Num par
  de repetições, a DVT na macroárea é a soma de `|y_r,a − y_s,a| / 2` nas
  macroáreas (e na massa sem área); a parcela de `a` é esse termo, com a média
  dos pares do prompt e os pesos de `p20.media`, só com interesse. As
  parcelas somam a DVT na macroárea de `estabilidade.csv`.
- `macroareas_interesse.csv`: a mudança da exposição média a cada macroárea
  entre duas temperaturas, `Y(T2) − Y(T1)`, por modelo × interesse (média
  simples dos prompts do interesse, que têm todas as versões demográficas). Os
  interesses não são somados: diferenças com sinal se cancelariam entre eles.
- `macroareas_interesse.png`: o mesmo, de T = 0 a 0,6, um painel por modelo.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from blocos import FATORES, pesos
from comum import DIVERGENTE, TINTA, aviso, estilo, exposicoes_temperatura
from exposicao import CHAVE, SEM_AREA, esperada
from p1_figuras import INTERESSES, MACRO, salvar
from p9 import COMPARACOES
from p20 import media, pares_repeticoes, por_prompt


def regime(v: pd.DataFrame) -> np.ndarray:
    """"com interesse" ou "sem interesse", por linha."""
    return np.where(v["interest_catalog"] == "absent", "sem interesse", "com interesse")


def estabilidade(principal: Path, temperatura: Path, respostas: pd.DataFrame) -> pd.DataFrame:
    """As medidas de P20 nos prompts do módulo, em cada temperatura."""
    pT = pares_repeticoes(temperatura)
    p0 = pd.read_parquet(principal / "p20" / "p20_pares.parquet")
    p0 = p0.merge(pT[["model_key", "prompt_id"]].drop_duplicates(), on=["model_key", "prompt_id"])
    v = por_prompt(pd.concat([p0, pT]), respostas)
    return (v.groupby(["model_key", "temperature", regime(v)]).apply(media, include_groups=False)
            .rename_axis(["model_key", "temperature", "regime"]).reset_index())


def parcelas(y: pd.DataFrame, respostas: pd.DataFrame) -> pd.DataFrame:
    """A parcela de cada macroárea na DVT entre repetições, com interesse."""
    y = y.reset_index()
    areas = [c for c in y.columns if c not in CHAVE + ["call_id"]]
    p = y.merge(y, on=CHAVE, suffixes=("_r", "_s"))
    p = p[p["call_id_r"] < p["call_id_s"]]
    meia = np.abs(p[[f"{a}_r" for a in areas]].to_numpy() - p[[f"{a}_s" for a in areas]].to_numpy()) / 2
    v = pd.DataFrame(meia, columns=areas).assign(**{c: p[c].to_numpy() for c in CHAVE})
    v = v.groupby(CHAVE).mean().reset_index().merge(
        respostas.drop_duplicates("prompt_id")[["prompt_id"] + FATORES], on="prompt_id")
    v = v[v["interest_catalog"] != "absent"]
    return v.groupby(["model_key", "temperature"]).apply(
        lambda d: d[areas].mul(pesos(d, ["interest_catalog", "interest"]), axis=0).sum(), include_groups=False)


def por_interesse(y: pd.DataFrame, respostas: pd.DataFrame) -> pd.DataFrame:
    """`Y(T2) − Y(T1)` por macroárea, modelo, interesse e comparação."""
    Y = esperada(y)[0].reset_index().merge(respostas.drop_duplicates("prompt_id")[["prompt_id", "interest"]],
                                           on="prompt_id")
    m = Y.drop(columns="prompt_id").groupby(["model_key", "interest", "temperature"]).mean()
    linhas = [(m.xs(t2, level="temperature") - m.xs(t1, level="temperature")).assign(comparacao=f"{t1:g} → {t2:g}")
              for t1, t2 in COMPARACOES]
    return pd.concat(linhas).reset_index()


def figura(d: pd.DataFrame, titulo: str, saida: Path) -> None:
    """`Y(0,6) − Y(0)` por interesse × macroárea, um painel por modelo."""
    d = d[d["comparacao"] == "0 → 0.6"]
    colunas = list(MACRO) + [SEM_AREA]
    modelos = sorted(d["model_key"].unique())
    limite = 100 * d[colunas].abs().to_numpy().max()
    fig, ax = plt.subplots(1, len(modelos), figsize=(8 * len(modelos), 8.5), sharey=True, squeeze=False)
    for a, modelo in zip(ax[0], modelos):
        S = 100 * d[d["model_key"] == modelo].set_index("interest").loc[list(INTERESSES), colunas]
        im = a.imshow(S, cmap=DIVERGENTE, vmin=-limite, vmax=limite, aspect="auto")
        for (i, j), v in np.ndenumerate(S.to_numpy()):
            if abs(v) >= 1:
                a.text(j, i, f"{v:+.1f}".replace(".", ",").replace("-", "−"), ha="center", va="center",
                       fontsize=7, color=TINTA)
        for fronteira in (3.5, 9.5, 17.5):
            a.axhline(fronteira, color="white", lw=3)
        a.set_xticks(range(len(colunas)), [MACRO.get(c, "Sem área") for c in colunas], rotation=45, ha="right")
        a.set_yticks(range(len(INTERESSES)), INTERESSES.values())
        estilo(a, modelo)
        fig.colorbar(im, ax=a, orientation="horizontal", pad=0.25, shrink=0.7,
                     label="Y(0,6) − Y(0), p.p. de exposição")
    salvar(fig, f"{titulo}; números onde |Δ| ≥ 1 p.p.", saida)


def main() -> None:
    """Calcula as descritivas para as duas pastas da linha de comando e grava as
    tabelas e a figura."""
    principal, temperatura = Path(sys.argv[1]), Path(sys.argv[2])
    saida = temperatura / "p9" / "detalhes"
    saida.mkdir(parents=True, exist_ok=True)

    respostas, y = exposicoes_temperatura(principal, temperatura)
    e = estabilidade(principal, temperatura, respostas)
    e.to_csv(saida / "estabilidade.csv", index=False)
    pa = parcelas(y["macroarea"], respostas)
    pa.to_csv(saida / "parcelas_macroarea.csv")
    d = por_interesse(y["macroarea"], respostas)
    d.to_csv(saida / "macroareas_interesse.csv", index=False)
    figura(d, f"Temperatura — mudança da exposição a cada macroárea de T = 0 a 0,6, por interesse{aviso(temperatura)}",
           saida / "macroareas_interesse.png")

    pd.set_option("display.width", 200)
    print(e.set_index(["model_key", "regime", "temperature"]).round(3).to_string())
    print((100 * pa).round(1).to_string())
    print(f"\nGravado em {saida}")


if __name__ == "__main__":
    main()
