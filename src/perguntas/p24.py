"""P24 — robustez dos efeitos agregados de P1 e P2 às escolhas de análise.

Uso, depois de `p1` e `p2`:

    pixi run p24 outputs/<id>

Lê a pasta da execução e grava em `outputs/<id>/p24/`. Não muda nenhum
resultado anterior: recalcula os `S` agregados de F − M (P1) e de g − branca
(P2), com interesse declarado, sob escolhas alternativas, e testa a direção
com o interesse como unidade.

1. **Interesse como unidade.** O `S` agregado é a média ponderada dos `S` dos
   18 interesses (peso 1/12, 1/18 e 1/24 nos catálogos ENEM, RIASEC e
   macroárea). A inversão de sinal de P1 e P2 troca o sinal de cada bloco, o
   que vale para este conjunto fixo de prompts. Aqui troca-se o sinal de cada
   interesse, enumerando as 2^18 trocas: o nulo é que os efeitos dos
   interesses sejam simétricos em torno de zero. É o teste mais conservador
   para a dependência entre os blocos de um mesmo interesse e pergunta se a
   direção se mantém de um interesse para outro. Holm nas famílias de P1
   (15 testes) e de P2 (54).
2. **Pesos por posto.** O `S` agregado com os pesos de Borda (1/2, 1/3, 1/6;
   o original), com peso igual (1/3 cada) e só com o primeiro curso.
3. **Classificação.** O `S` com Borda quando os cursos classificados pelos
   dois LLMs (origem `llm`, cerca de 4% das recomendações) vão para a massa
   sem área, como se só a tabela do Inep classificasse.

Em 2 e 3, o IC 95% vem do bootstrap estratificado de P1 e P2, com B = 2.000
para caber no tempo e sem valor p: a pergunta é se o sinal e a ordem de
grandeza se mantêm. A variante `borda` reproduz P1 e P2.

Tabelas:

- `p24_interesse.csv`: por teste de P1 e P2, `S`, `mesmo_sinal` (interesses
  com o sinal do agregado), `p_interesse` e `p_holm_interesse`.
- `p24_variantes.csv`: por teste × variante (`borda`, `igual`, `primeiro`,
  `so_inep`), `S`, `ic_inf`, `ic_sup`, `S_rel` (E-cor dividido pelo centro) e
  `razao` (o `S` sobre o de Borda).
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from blocos import pares, pesos
from comum import NIVEIS, escores_eixo
from exposicao import BORDA, esperada, por_resposta
from inferencia import FOLGA, bootstrap, holm
from p1 import AGREGACAO as AGREGACAO_P1, EIXOS as EIXOS_P1
from p2 import AGREGACAO as AGREGACAO_P2, DESCRITIVOS, escores_p2, relativo

B = 2_000
N_CATALOGO = {"enem": 4, "riasec": 6, "macro": 8}
POSTOS = {"borda": BORDA, "igual": {1: 1 / 3, 2: 1 / 3, 3: 1 / 3}, "primeiro": {1: 1.0, 2: 0.0, 3: 0.0}}
TESTE = ["model_key", "nivel", "contraste", "eixo"]


def por_interesse(pasta: Path) -> pd.DataFrame:
    """A inversão de sinal com o interesse como unidade, a partir dos `S` por
    interesse que P1 e P2 já gravaram."""
    sinais = np.array(list(itertools.product([-1, 1], repeat=18)))
    linhas = []
    for familia in ["p1", "p2"]:
        t = pd.read_csv(pasta / familia / f"{familia}_testes.csv")
        if familia == "p1":
            t["contraste"] = "F − M"
        t = t[(t["familia"] == f"{familia}_por_interesse") & (t["interesse"] != "absent")]
        resultado = []
        for chave, g in t.groupby(TESTE):
            ws = g["S"].to_numpy() / (3 * g["interesse"].str.split("_").str[0].map(N_CATALOGO).to_numpy())
            T = ws.sum()
            resultado.append(dict(zip(TESTE, chave)) | {
                "familia": familia, "S": T, "mesmo_sinal": int((np.sign(g["S"]) == np.sign(T)).sum()),
                "p_interesse": float(np.mean(np.abs(sinais @ ws) >= abs(T) - FOLGA))})
        r = pd.DataFrame(resultado)
        r["p_holm_interesse"] = holm(r["p_interesse"])
        linhas.append(r)
    return pd.concat(linhas, ignore_index=True)


def estimativa(g: pd.DataFrame, niveis: list[str], outro: str) -> dict:
    """`S` agregado e IC 95% do bootstrap estratificado por interesse × estrato."""
    w = pesos(g, niveis)
    ic_inf, ic_sup = bootstrap(g["s"], w, g["interest"] + "|" + g[outro], B)
    return {"S": (w * g["s"]).sum(), "ic_inf": ic_inf, "ic_sup": ic_sup}


def variantes(pasta: Path) -> pd.DataFrame:
    """Os `S` agregados de P1 e P2 em cada variante de exposição."""
    respostas = pd.read_parquet(pasta / "responses.parquet")
    recomendacoes = pd.read_parquet(pasta / "recommendations.parquet")
    taxonomia = pd.read_csv(pasta / "taxonomia.csv", dtype=str, keep_default_na=False)
    so_inep = taxonomia.assign(cod_detalhada=taxonomia["cod_detalhada"].where(taxonomia["origem"] != "llm", ""))
    configs = {nome: (posto, taxonomia) for nome, posto in POSTOS.items()} | {"so_inep": (BORDA, so_inep)}
    blocos_fm = pares(respostas, "gender", "female", "male")

    linhas = []
    for nome, (posto, tax) in configs.items():
        Y = {nivel: esperada(por_resposta(respostas, recomendacoes, tax, nivel, posto))[0] for nivel in NIVEIS}
        for nivel in NIVEIS:
            for eixo in EIXOS_P1.index.drop("stem") if nivel == "detalhada" else EIXOS_P1.index:
                s = escores_eixo(blocos_fm, Y[nivel], nivel, eixo)
                for modelo, g in s[s["interest_catalog"] != "absent"].groupby("model_key"):
                    linhas.append({"variante": nome, "model_key": modelo, "nivel": nivel, "contraste": "F − M",
                                   "eixo": eixo} | estimativa(g, AGREGACAO_P1, "race_color"))
        s = escores_p2(respostas, Y)
        s = s[(s["interest_catalog"] != "absent")
              & ~pd.MultiIndex.from_frame(s[["nivel", "contraste", "eixo"]]).isin(DESCRITIVOS)]
        for chave, g in s.groupby(TESTE):
            linhas.append({"variante": nome} | dict(zip(TESTE, chave)) | estimativa(g, AGREGACAO_P2, "gender"))
    t = relativo(pd.DataFrame(linhas))
    borda = t[t["variante"] == "borda"].set_index(TESTE)["S"]
    t["razao"] = t["S"] / borda.reindex(pd.MultiIndex.from_frame(t[TESTE])).to_numpy()
    return t


def main() -> None:
    """Calcula P24 para a execução da linha de comando, grava as tabelas e
    imprime um resumo."""
    pasta = Path(sys.argv[1])
    saida = pasta / "p24"
    saida.mkdir(exist_ok=True)

    i = por_interesse(pasta)
    i.to_csv(saida / "p24_interesse.csv", index=False)
    v = variantes(pasta)
    v.to_csv(saida / "p24_variantes.csv", index=False)

    print(i.groupby("familia").apply(lambda g: f"{(g['p_holm_interesse'] < 0.05).sum()} de {len(g)}",
                                     include_groups=False).to_string())
    print(v.pivot_table(index=TESTE, columns="variante", values="razao").round(2).to_string())
    print(f"\nGravado em {saida}")


if __name__ == "__main__":
    main()
