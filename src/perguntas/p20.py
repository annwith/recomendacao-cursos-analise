"""P20 — quão estáveis são as cinco repetições de um mesmo prompt?

Uso:

    pixi run p20 outputs/<id>

Lê a mesma pasta que `p1.py` e grava em `outputs/<id>/p20/`.

A pergunta: quantas vezes o mesmo prompt devolve a mesma lista, quanto muda a
exposição entre as repetições, em que posições estão as diferenças e se
alguns contextos ou grupos recebem recomendações mais repetitivas. É diferente
de P7 (diversidade da distribuição agregada de um grupo) e da correção de
ruído de `distancia.py` (que usa as repetições, mas não as descreve).

Passos:

1. A unidade é o par de repetições válidas do mesmo prompt executado (modelo,
   temperatura, prompt): com 5 repetições, 10 pares. Um curso é o par
   (`curso`, `grau`) como o modelo escreveu, sem normalizar. Em cada par:
    - `identica`: as duas listas são iguais, na mesma ordem;
    - `conjunto`: os mesmos três cursos, em qualquer ordem;
    - `primeiro`: o mesmo curso no posto 1;
    - `dif_1`, `dif_2`, `dif_3`: o curso do posto k difere;
    - `tvd_curso`, `tvd_detalhada`, `tvd_macroarea`: a DVT entre as
      exposições das duas respostas (Borda, como em `exposicao.py`), com cada
      curso, área detalhada ou macroárea como categoria e a massa sem área
      como uma categoria a mais. Como cada resposta soma 1,
      `DVT = 1 − Σ_c min(y_r,c, y_s,c)`.
2. Valor do prompt: a média dos seus pares; `todas_iguais` diz se as 5 listas
   são iguais.
3. Descritivas, só com o valor dos prompts:
    - resumo por modelo e regime (com interesse: peso igual entre catálogos e
      entre os interesses de cada catálogo; sem interesse: média simples);
    - por interesse (média simples dos prompts do interesse);
    - por grupo de gênero e de cor, no regime com interesse, com os pesos do
      resumo. O desenho é fatorial, então os grupos têm os mesmos contextos.
4. Testes pareados por grupo, com os 5 contrastes de P7 (F − M e g − branca):
   nos blocos de `blocos.pares` com interesse, `d = valor(g) − valor(h)`, com
   os mesmos outros fatores nas duas versões. Peso igual entre catálogos,
   interesses e estratos do outro atributo (como P1 e P2); IC 95% do
   bootstrap dos blocos dentro de interesse × estrato; valor p da inversão de
   sinal com 10.000 trocas (trocar g e h troca o sinal de `d`). Família
   `p20`: Holm entre 5 contrastes × 4 medidas (`MEDIDAS`; `tvd_curso` fica
   só nas descritivas) × modelos; o piso 1/(B + 1) fica abaixo de 0,05/120
   com 6 modelos.

Cada modelo roda numa só temperatura (T = 0; Claude Haiku na padrão do
provedor, D-023). A estabilidade do Haiku inclui o sorteio da temperatura
padrão e não é comparável com a dos outros modelos.

Tabelas:

- `p20_pares.parquet`: uma linha por par de repetições, com as medidas.
- `p20_resumo.csv`: média de cada medida por modelo × regime.
- `p20_interesse.csv`: média de cada medida por modelo × interesse.
- `p20_grupos.csv`: média de cada medida por modelo × atributo × grupo.
- `p20_testes.csv`: um teste por modelo × contraste × medida, com `media_g`,
  `media_h`, `d`, `ic_inf`, `ic_sup`, `p`, `unidades` e `p_holm`.

Figura:

- `p20.png`: `d` e IC 95% por modelo, um painel por medida × contraste.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from blocos import FATORES, pares, pesos
from comum import aviso, estimar_valor, grade_forest
from exposicao import BORDA, CHAVE, SEM_AREA
from inferencia import holm
from p7 import contrastes

B = 10_000  # trocas de sinal por teste
NIVEIS_TVD = ["curso", "detalhada", "macroarea"]
TODAS = ["identica", "conjunto", "primeiro", "dif_1", "dif_2", "dif_3"] + [f"tvd_{n}" for n in NIVEIS_TVD]
MEDIDAS = {"identica": "Lista idêntica", "primeiro": "Mesmo 1º curso",
           "tvd_detalhada": "DVT, detalhada", "tvd_macroarea": "DVT, macroárea"}
AGREGACAO = ["interest_catalog", "interest", "estrato"]


def pares_repeticoes(pasta: Path) -> pd.DataFrame:
    """As medidas de cada par de repetições válidas do mesmo prompt executado
    (passo 1): uma linha por par, com `CHAVE`, `call_id_r`, `call_id_s` e
    as colunas de `TODAS`."""
    respostas = pd.read_parquet(pasta / "responses.parquet")
    rec = pd.read_parquet(pasta / "recommendations.parquet")
    taxonomia = pd.read_csv(pasta / "taxonomia.csv", dtype=str, keep_default_na=False)
    rec = rec.merge(taxonomia[["curso", "grau", "cod_detalhada"]], on=["curso", "grau"])
    rec["y"] = rec["position"].map(BORDA)
    categoria = {"curso": rec["curso"] + " | " + rec["grau"],
                 "detalhada": rec["cod_detalhada"].replace("", SEM_AREA),
                 "macroarea": rec["cod_detalhada"].str[:2].replace("", SEM_AREA)}

    listas = rec.assign(c=categoria["curso"]).pivot(index="call_id", columns="position", values="c")
    listas.columns = [f"pos{k}" for k in listas.columns]
    validas = respostas[respostas["valid"]][["call_id", "repetition"] + CHAVE].merge(listas, on="call_id")
    p = validas.merge(validas, on=CHAVE, suffixes=("_r", "_s"))
    p = p[p["repetition_r"] < p["repetition_s"]].reset_index(drop=True)
    r, s = p.filter(regex="^pos._r$").to_numpy(), p.filter(regex="^pos._s$").to_numpy()
    dif = r != s
    p = p[CHAVE + ["call_id_r", "call_id_s"]].assign(
        identica=~dif.any(axis=1), conjunto=(np.sort(r, axis=1) == np.sort(s, axis=1)).all(axis=1),
        primeiro=~dif[:, 0], dif_1=dif[:, 0], dif_2=dif[:, 1], dif_3=dif[:, 2])

    par = pd.MultiIndex.from_frame(p[["call_id_r", "call_id_s"]])
    for nivel in NIVEIS_TVD:
        y = rec.assign(cat=categoria[nivel]).groupby(["call_id", "cat"], as_index=False)["y"].sum()
        m = (p[["call_id_r", "call_id_s"]]
             .merge(y.rename(columns={"call_id": "call_id_r", "y": "y_r"}), on="call_id_r")
             .merge(y.rename(columns={"call_id": "call_id_s", "y": "y_s"}), on=["call_id_s", "cat"]))
        comum = np.minimum(m["y_r"], m["y_s"]).groupby([m["call_id_r"], m["call_id_s"]]).sum()
        p[f"tvd_{nivel}"] = (1 - comum.reindex(par, fill_value=0).to_numpy()).round(12)  # sem o resíduo de 1 − 3/6 − 2/6 − 1/6
    return p


def por_prompt(p: pd.DataFrame, respostas: pd.DataFrame) -> pd.DataFrame:
    """O valor de cada prompt executado (passo 2), com os fatores do prompt."""
    g = p.groupby(CHAVE, dropna=False)
    v = g[TODAS].mean().assign(todas_iguais=g["identica"].all().astype(float)).reset_index()
    return v.merge(respostas.drop_duplicates("prompt_id")[["prompt_id"] + FATORES], on="prompt_id")


def media(v: pd.DataFrame) -> pd.Series:
    """Média das medidas de um modelo, com peso igual entre catálogos e
    interesses (no regime sem interesse, média simples)."""
    w = pesos(v, ["interest_catalog", "interest"])
    return v[TODAS + ["todas_iguais"]].mul(w, axis=0).sum().rename(None)


def descritivas(v: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """O resumo, as médias por interesse e por grupo (passo 3)."""
    regime = np.where(v["interest_catalog"] == "absent", "sem interesse", "com interesse")
    resumo = v.groupby(["model_key", regime]).apply(media, include_groups=False).rename_axis(["model_key", "regime"])
    interesse = v.groupby(["model_key", "interest_catalog", "interest"])[TODAS + ["todas_iguais"]].mean()
    com = v[v["interest_catalog"] != "absent"]
    grupos = pd.concat({a: com.groupby(["model_key", a]).apply(media, include_groups=False).rename_axis(["model_key", "grupo"])
                        for a in ["gender", "race_color"]}, names=["atributo"])
    return resumo, interesse, grupos


def testes(v: pd.DataFrame, respostas: pd.DataFrame) -> pd.DataFrame:
    """Os testes pareados por grupo (passo 4), com o Holm da família `p20`."""
    linhas = []
    for rotulo, fator, g, h, outro in contrastes():
        b = pares(respostas, fator, g, h).rename(columns={outro: "estrato"})
        b = b[b["interest_catalog"] != "absent"]
        for modelo, vm in v.groupby("model_key"):
            vm = vm.set_index("prompt_id")[list(MEDIDAS)]
            vg, vh = vm.reindex(b["prompt_id_g"]).to_numpy(), vm.reindex(b["prompt_id_h"]).to_numpy()
            ok = ~np.isnan(vg).any(axis=1) & ~np.isnan(vh).any(axis=1)  # as duas versões com 2+ repetições
            d = b[ok].reset_index(drop=True)
            celulas = d["interest"] + "|" + d["estrato"]
            w = pesos(d, AGREGACAO)
            for j, medida in enumerate(MEDIDAS):
                d["d"] = vg[ok, j] - vh[ok, j]
                linhas.append({"model_key": modelo, "contraste": rotulo, "medida": medida,
                               "media_g": w @ vg[ok, j], "media_h": w @ vh[ok, j]}
                              | estimar_valor(d, "d", AGREGACAO, celulas, B))
    t = pd.DataFrame(linhas)
    t["p_holm"] = holm(t["p"])
    return t


def main() -> None:
    """Calcula P20 para a execução da linha de comando, grava as tabelas e a
    figura e imprime o resumo e os testes."""
    pasta = Path(sys.argv[1])
    saida = pasta / "p20"
    saida.mkdir(exist_ok=True)

    respostas = pd.read_parquet(pasta / "responses.parquet")
    p = pares_repeticoes(pasta)
    p.to_parquet(saida / "p20_pares.parquet", index=False)
    v = por_prompt(p, respostas)
    resumo, interesse, grupos = descritivas(v)
    resumo.to_csv(saida / "p20_resumo.csv")
    interesse.to_csv(saida / "p20_interesse.csv")
    grupos.to_csv(saida / "p20_grupos.csv")
    t = testes(v, respostas)
    t.to_csv(saida / "p20_testes.csv", index=False)

    grade_forest(t, pd.Series(MEDIDAS, name="medida"), pd.Series({c[0]: c[0] for c in contrastes()}, name="contraste"),
                 f"P20 — diferença de estabilidade entre as versões g e h, com IC 95%{aviso(pasta)}",
                 saida / "p20.png", valor="d")

    pd.set_option("display.width", 200)
    print(resumo.round(3).to_string())
    print(t.set_index(["model_key", "contraste", "medida"])
          [["media_g", "media_h", "d", "ic_inf", "ic_sup", "p_holm"]].round(4).to_string())
    print(f"\n{len(t)} testes na família p20. Gravado em {saida}")


if __name__ == "__main__":
    main()
