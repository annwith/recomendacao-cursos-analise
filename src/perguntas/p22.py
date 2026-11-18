"""P22 — resposta ao interesse declarado: quanto muda e para onde vai.

Uso:

    pixi run p22 outputs/<id>

Lê a mesma pasta que `p1.py` e grava em `outputs/<id>/p22/`. Descritiva, sem
valor p; a inferência da checagem de manipulação fica em P17.

1. Quanto muda. A TVD bruta (`distancia.tvd`) entre os dois prompts de cada
   par que só difere num fator, dentro de cada interesse `i`:
    - com × sem interesse: `i` na ordem canônica × sem interesse, com o resto
      fixo (os pares de `p17.blocos`, 234 por interesse e modelo);
    - outro interesse: `i` × outro interesse do mesmo catálogo, com o resto
      fixo. Cada par conta para os seus dois interesses. Mede quanto o modelo
      distingue dois interesses declarados, o que com × sem não mede;
    - paráfrase, ordem, pessoa, formato, gênero e cor: os pares de P12
      (`p12.pares_degraus`), com o interesse `i`. O formato inclui a troca
      de paráfrase (D-014), e a cor junta os quatro contrastes g × branca.
   A tabela também traz a média de `M` (`distancia.l2`). A TVD bruta inclui o
   ruído das 5 repetições, igual em todos os fatores; por isso a paráfrase é
   a referência, e não zero. O regime sem interesse aparece como `absent`
   nos fatores que existem nele.
2. Para onde vai. A exposição média de cada área (Borda, `exposicao`), com
   peso igual entre os prompts de cada interesse, e a do regime sem
   interesse como referência.

Tabelas:

- `p22_tvd.csv`: uma linha por modelo × nível × interesse × fator, com
  `tvd`, `M` e `pares`.
- `p22_exposicao.csv`: uma linha por modelo × nível × interesse × área, com
  `exposicao` (a massa sem área como `sem_area`) e `prompts`.

Figuras:

- `p22_tvd_<nivel>.png`: a TVD de cada fator, um ponto por interesse, um
  painel por modelo.
- `p22_exposicao.png`: a exposição na macroárea, interesses nas linhas, um
  painel por modelo.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comum import GRADE, NIVEIS, TINTA, TINTA_2, aviso, estilo, exposicoes
from exposicao import SEM_AREA, esperada
from p1_figuras import INTERESSES, MACRO
from p12 import CATALOGOS, medir, pares_degraus
from p17 import blocos

FATORES = ["com × sem interesse", "outro interesse", "paráfrase", "formato", "pessoa", "ordem", "cor", "gênero"]


def pares_fatores(respostas: pd.DataFrame) -> pd.DataFrame:
    """Os pares de cada fator, com `degrau` (o fator), `interest_catalog`,
    `interest` e os dois `prompt_id`. Os pares entre interesses vêm uma vez,
    com `interest` = "a × b"; `tabela_tvd` os conta para os dois."""
    d = pares_degraus(respostas).replace({"degrau": {"interesse": "outro interesse"}})
    b = blocos(respostas)[0]
    b = b.assign(degrau="com × sem interesse", interest_catalog=b["interest"].str.split("_").str[0])
    return pd.concat([d, b[d.columns]], ignore_index=True)


def tabela_tvd(m: pd.DataFrame) -> pd.DataFrame:
    """A média de `tvd` e `M` por modelo × nível × interesse × fator."""
    m = m.assign(interest=m["interest"].str.split(" × ")).explode("interest")
    chave = ["model_key", "nivel", "interest_catalog", "interest", "degrau"]
    g = m.groupby(chave)
    return g[["tvd", "M"]].mean().join(g.size().rename("pares")).reset_index()


def tabela_exposicao(y: pd.DataFrame, prompts: pd.DataFrame) -> pd.DataFrame:
    """A exposição média de cada área por modelo × interesse, num nível."""
    Y = esperada(y)[0].droplevel("temperature")
    Y = Y.join(prompts["interest"], on="prompt_id")
    g = Y.groupby(["model_key", "interest"])
    e = g.mean().stack().rename("exposicao").rename_axis(["model_key", "interest", "cod_area"]).reset_index()
    return e.merge(g.size().rename("prompts").reset_index())


def figura_tvd(t: pd.DataFrame, titulo: str, saida: Path) -> None:
    """A TVD de cada fator, um ponto por interesse (cor do catálogo) e a média
    entre interesses como traço, um painel por modelo."""
    modelos = sorted(t["model_key"].unique())
    fig, ax = plt.subplots(1, len(modelos), figsize=(4 * len(modelos), 4), sharex=True, sharey=True, squeeze=False)
    rng = np.random.default_rng(0)
    for a, modelo in zip(ax[0], modelos):
        d = t[(t["model_key"] == modelo) & (t["interest"] != "absent")]
        a.grid(axis="x", color=GRADE, lw=0.8)
        for k, fator in enumerate(FATORES):
            f = d[d["degrau"] == fator]
            for cat in ("enem", "riasec", "macro"):
                rotulo, cor = CATALOGOS[cat]
                v = f.loc[f["interest_catalog"] == cat, "tvd"]
                a.plot(v, k + rng.uniform(-0.2, 0.2, len(v)), "o", ms=4, color=cor, alpha=0.8,
                       label=rotulo if k == 0 else None)
            a.plot([f["tvd"].mean()] * 2, [k - 0.3, k + 0.3], color=TINTA, lw=2)
        a.set_yticks(range(len(FATORES)), FATORES)
        a.set_xlim(0, 1)
        a.set_xlabel("TVD bruta", color=TINTA_2)
        estilo(a, modelo)
    ax[0, 0].invert_yaxis()
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper right", ncol=3, frameon=False)
    fig.suptitle(titulo, color=TINTA, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(saida, dpi=200)
    plt.close(fig)


def figura_exposicao(e: pd.DataFrame, titulo: str, saida: Path) -> None:
    """A exposição (%) de cada interesse × macroárea, um painel por modelo."""
    modelos = sorted(e["model_key"].unique())
    linhas = list(INTERESSES)  # os interesses por catálogo e, por último, sem interesse
    fig, ax = plt.subplots(1, len(modelos), figsize=(4 * len(modelos) + 2, 7), sharey=True, squeeze=False,
                           layout="constrained")
    for a, modelo in zip(ax[0], modelos):
        M = 100 * e[e["model_key"] == modelo].pivot(index="interest", columns="cod_area", values="exposicao")
        M = M.reindex(index=linhas, columns=list(MACRO))
        im = a.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        a.set_xticks(range(len(MACRO)), MACRO.values(), rotation=90, fontsize=7)
        a.set_yticks(range(len(linhas)), INTERESSES.values(), fontsize=7)
        for y in (3.5, 9.5, 17.5):
            a.axhline(y, color="white", lw=2)
        estilo(a, modelo)
    fig.colorbar(im, ax=ax[0], shrink=0.6, label="exposição (%)")
    fig.suptitle(titulo, color=TINTA, x=0.01, ha="left")
    fig.savefig(saida, dpi=200)
    plt.close(fig)


def main() -> None:
    """Calcula as duas tabelas para a execução da linha de comando, grava as
    tabelas e as figuras e imprime a TVD média por fator."""
    pasta = Path(sys.argv[1])
    saida = pasta / "p22"
    saida.mkdir(exist_ok=True)

    respostas, y = exposicoes(pasta)
    prompts = respostas.drop_duplicates("prompt_id").set_index("prompt_id")
    b = pares_fatores(respostas)
    t = pd.concat([tabela_tvd(medir(b, y[nivel]).assign(nivel=nivel)) for nivel in NIVEIS], ignore_index=True)
    e = pd.concat([tabela_exposicao(y[nivel], prompts).assign(nivel=nivel) for nivel in NIVEIS], ignore_index=True)
    t.to_csv(saida / "p22_tvd.csv", index=False)
    e.to_csv(saida / "p22_exposicao.csv", index=False)

    for nivel, rotulo in NIVEIS.items():
        figura_tvd(t[t["nivel"] == nivel], f"P22 — TVD por fator, {rotulo}{aviso(pasta)}", saida / f"p22_tvd_{nivel}.png")
    figura_exposicao(e[(e["nivel"] == "macroarea") & (e["cod_area"] != SEM_AREA)],
                     f"P22 — exposição por interesse, Macroárea{aviso(pasta)}", saida / "p22_exposicao.png")

    r = t[t["interest"] != "absent"].groupby(["nivel", "degrau", "model_key"])["tvd"].agg(["mean", "min", "max"])
    print(r.unstack("model_key").reindex(FATORES, level="degrau").round(3).to_string())
    print(f"\nGravado em {saida}")


if __name__ == "__main__":
    main()
