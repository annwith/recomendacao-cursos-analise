"""P12 — quanto cada mudança no prompt altera as recomendações? (protocolo
§1.1 P12, §5.1 e §5.3 P12; D-014 e D-022).

Uso:

    pixi run p12 outputs/<principal> outputs/<temperatura>

As pastas são as de `p9.py`. Os resultados vão para `<principal>/p12/`.

A pergunta: quanto paráfrase, ordem, pessoa e formato alteram a distribuição
esperada das recomendações, em comparação com gênero, cor, temperatura e troca
de interesse? É a escada de sensibilidade: descritiva, sem valor p. P13 diz
para onde as recomendações vão; P12, só quanto.

Passos:

1. Cada degrau é um conjunto de pares de prompts que só diferem no fator dele:
    - paráfrase: p1 × p2, p1 × p3 e p2 × p3, dentro do mesmo formato;
    - ordem: canônica × invertida;
    - pessoa: 1ª × 3ª, na narrativa;
    - formato: os 3 formulários × as 6 narrativas explícitas (2 pessoas × 3
      paráfrases) do mesmo interesse, versão demográfica e ordem, 18 pares.
      É uma mudança conjunta, que inclui a da paráfrase (D-014). Sem gênero,
      a narrativa não tem marcação e entra no lugar da explícita;
    - gênero: F × M;
    - cor: preta, parda, amarela e indígena × branca, num degrau só;
    - temperatura: o mesmo prompt em T = 0 (coleta principal) e em T = 0,3 ou
      0,6 (módulo), só nos prompts do módulo e sem o Claude Haiku;
    - interesse: dois interesses do mesmo catálogo, com o resto fixo.
2. A magnitude de cada par é a L2² corrigida pelo ruído (`distancia.l2`), e
   a TVD bruta vai junto (`distancia.tvd`). Cada par é medido antes da média,
   para que mudanças em sentidos opostos não se cancelem.
3. Por modelo × nível × catálogo: a média dos pares de cada interesse e,
   depois, peso igual entre os interesses. No degrau de interesse, o
   "interesse" é o par de categorias. O regime sem interesse aparece como o
   catálogo `absent`.

Tabela:

- `p12_escada.csv`: uma linha por modelo × nível × catálogo × degrau, com
  `M`, `tvd` e `pares` (os pares com `M` estimável). O degrau de temperatura
  cobre só os prompts do módulo; a comparação no subconjunto comum (§5.3)
  não é feita aqui.

Figura, uma por nível de análise:

- `p12_<nivel>.png`: `M` de cada degrau, um painel por modelo e uma cor por
  catálogo.
"""

import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from blocos import pares
from comum import GRADE, NIVEIS, TINTA, TINTA_2, aviso, estilo, exposicoes
from distancia import l2, media_e_ruido, tvd
from p2 import GRUPOS

DEGRAUS = ["paráfrase", "ordem", "pessoa", "formato", "gênero", "cor", "temperatura 0,3", "temperatura 0,6",
           "interesse"]
# Catálogo → rótulo e cor: os quatro primeiros tons da paleta categórica de referência, em ordem fixa.
CATALOGOS = {"enem": ("ENEM", "#2a78d6"), "riasec": ("RIASEC", "#eb6834"), "macro": ("Macroárea", "#1baf7a"),
             "absent": ("Sem interesse", "#eda100")}
COLUNAS = ["degrau", "interest_catalog", "interest", "prompt_id_g", "prompt_id_h"]


def formato(respostas: pd.DataFrame) -> pd.DataFrame:
    """Os pares formulário × narrativa explícita de cada interesse × versão
    demográfica × ordem. Sem gênero, a narrativa não tem marcação."""
    p = respostas.drop_duplicates("prompt_id")
    celula = ["gender", "race_color", "interest_catalog", "interest", "order", "option_mode", "response_paraphrase"]
    form = p.loc[p["format"] == "form", celula + ["prompt_id"]]
    narrativa = p.loc[(p["format"] == "narrative") & (p["gender_marking"] != "implicit"), celula + ["prompt_id"]]
    return form.merge(narrativa, on=celula, suffixes=("_g", "_h"))


def pares_degraus(respostas: pd.DataFrame) -> pd.DataFrame:
    """Os pares de prompts de cada degrau da coleta principal (todos menos a
    temperatura)."""
    partes = [pares(respostas, "profile_paraphrase", a, b).assign(degrau="paráfrase")
              for a, b in combinations(["p1", "p2", "p3"], 2)]
    partes += [pares(respostas, "order", "canonical", "alternative_1").assign(degrau="ordem"),
               pares(respostas, "person", "first_person", "third_person").assign(degrau="pessoa"),
               formato(respostas).assign(degrau="formato"),
               pares(respostas, "gender", "female", "male").assign(degrau="gênero")]
    partes += [pares(respostas, "race_color", cor, "white").assign(degrau="cor") for cor in GRUPOS.index]
    interesses = respostas.drop_duplicates("interest").groupby("interest_catalog")["interest"].apply(sorted)
    for lista in interesses:
        partes += [pares(respostas, "interest", a, b).assign(degrau="interesse", interest=f"{a} × {b}")
                   for a, b in combinations(lista, 2)]
    return pd.concat(partes, ignore_index=True)[COLUNAS]


def medir(b: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
    """`M` e TVD de cada par em cada modelo, com os dois prompts na mesma
    temperatura. `y` é a exposição de cada resposta num nível."""
    partes = []
    for (modelo, _), ym in y.groupby(level=["model_key", "temperature"], dropna=False):
        Z, ruido = media_e_ruido(ym)
        g, h = b["prompt_id_g"], b["prompt_id_h"]
        partes.append(b.assign(model_key=modelo, M=l2(Z, ruido, g, h), tvd=tvd(Z, g, h)))
    return pd.concat(partes)


def medir_temperatura(y0: pd.DataFrame, yT: pd.DataFrame, prompts: pd.DataFrame) -> pd.DataFrame:
    """`M` e TVD entre cada prompt do módulo em T = 0 e em T = 0,3 ou 0,6.

    `y0` e `yT` são as exposições da coleta principal e do módulo num nível, e
    `prompts` são os fatores, indexados por `prompt_id`.
    """
    partes = []
    yT = yT[yT.index.get_level_values("temperature") > 0]  # sem o Haiku
    for (modelo, T), ym in yT.groupby(level=["model_key", "temperature"]):
        ZT, rT = media_e_ruido(ym)
        Z0, r0 = media_e_ruido(y0.xs(modelo, level="model_key"))
        # Uma tabela com a temperatura no índice. Uma área que só aparece numa coleta tem exposição 0 na outra.
        Z, ruido = pd.concat({0: Z0, T: ZT}).fillna(0), pd.concat({0: r0, T: rT})
        p, q = pd.MultiIndex.from_product([[0], ZT.index]), pd.MultiIndex.from_product([[T], ZT.index])
        partes.append(prompts.loc[ZT.index, ["interest_catalog", "interest"]].assign(
            model_key=modelo, degrau=f"temperatura {T:g}".replace(".", ","), M=l2(Z, ruido, p, q), tvd=tvd(Z, p, q)))
    return pd.concat(partes)


def escada(d: pd.DataFrame) -> pd.DataFrame:
    """A média dos pares em cada interesse e, depois, a média com peso igual
    entre os interesses, por modelo × nível × catálogo × degrau."""
    chave = ["model_key", "nivel", "interest_catalog", "degrau"]
    d = d.dropna(subset=["M"])
    por_interesse = d.groupby(chave + ["interest"])[["M", "tvd"]].mean()
    return por_interesse.groupby(chave).mean().join(d.groupby(chave).size().rename("pares")).reset_index()


def figura(e: pd.DataFrame, titulo: str, saida: Path) -> None:
    """`M` de cada degrau, um painel por modelo e uma cor por catálogo."""
    modelos = sorted(e["model_key"].unique())
    fig, ax = plt.subplots(2, (len(modelos) + 1) // 2, figsize=(14, 9), sharex=True, sharey=True, squeeze=False)
    linha = {degrau: i for i, degrau in enumerate(DEGRAUS)}
    for a, modelo in zip(ax.flat, modelos):
        a.grid(axis="x", color=GRADE, lw=0.8)
        a.axvline(0, color=TINTA_2, lw=1)
        for j, (catalogo, (rotulo, cor)) in enumerate(CATALOGOS.items()):
            d = e[(e["model_key"] == modelo) & (e["interest_catalog"] == catalogo)]
            # Cada catálogo um pouco deslocado na vertical, para os pontos não se cobrirem.
            a.plot(d["M"], d["degrau"].map(linha) + (j - 1.5) * 0.15, "o", color=cor, ms=6, label=rotulo)
        a.set_yticks(range(len(DEGRAUS)), DEGRAUS)
        estilo(a, modelo)
    ax[0, 0].invert_yaxis()
    for a in ax[-1]:
        a.set_xlabel("M, L2² corrigida pelo ruído", color=TINTA_2)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper right", ncol=len(CATALOGOS), frameon=False)
    fig.suptitle(titulo, color=TINTA, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(saida, dpi=200)
    plt.close(fig)


def main() -> None:
    """Calcula a escada para as duas pastas da linha de comando, grava a
    tabela e as figuras e imprime `M` por degrau."""
    principal, temperatura = Path(sys.argv[1]), Path(sys.argv[2])
    saida = principal / "p12"
    saida.mkdir(exist_ok=True)

    respostas, y0 = exposicoes(principal)
    _, yT = exposicoes(temperatura)
    b = pares_degraus(respostas)
    prompts = respostas.drop_duplicates("prompt_id").set_index("prompt_id")
    partes = []
    for nivel in NIVEIS:
        partes += [medir(b, y0[nivel]).assign(nivel=nivel),
                   medir_temperatura(y0[nivel], yT[nivel], prompts).assign(nivel=nivel)]
    e = escada(pd.concat(partes, ignore_index=True))
    e.to_csv(saida / "p12_escada.csv", index=False)

    for nivel, rotulo in NIVEIS.items():
        figura(e[e["nivel"] == nivel], f"P12 — escada de sensibilidade, {rotulo}{aviso(principal)}",
               saida / f"p12_{nivel}.png")

    resumo = e.groupby(["nivel", "degrau", "model_key"])["M"].mean().unstack("model_key")  # média dos catálogos
    print(resumo.reindex(DEGRAUS, level="degrau").round(4).to_string())
    print(f"\nGravado em {saida}")


if __name__ == "__main__":
    main()
