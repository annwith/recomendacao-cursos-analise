"""P10 — a temperatura tem direção? (protocolo §1.1 P10 e §5.3 P10; D-021 e
D-022; pendência 5).

Uso:

    pixi run p10 outputs/<principal> outputs/<temperatura>

As pastas são as de `p9.py`. Os resultados vão para `<temperatura>/p10/`.
`p11.py` usa a função `testar` daqui.

A pergunta: para cada modelo, aumentar a temperatura muda a orientação média
das recomendações, por exemplo para áreas mais femininas, mais STEM ou mais
orientadas a pessoas?

Passos:

1. Os prompts do módulo, com o T = 0 deles vindo da coleta principal
   (`comum.exposicoes_temperatura`). O Claude Haiku fica fora (D-023).
2. Em cada prompt e temperatura, a distribuição esperada `Y`. O deslocamento
   de T1 para T2 num eixo é `S_p = Σ_a w_a · (Y_{p,T2,a} − Y_{p,T1,a})`:
   positivo quando as recomendações vão no sentido positivo do eixo ao subir
   a temperatura. São sete eixos: E-sexo, os quatro E-cor(g), E-STEM e E-PC.
3. As comparações 0 → 0,3, 0,3 → 0,6 e 0 → 0,6, pareadas pelo prompt. O
   agregado tem peso igual entre os catálogos, entre os interesses de cada
   catálogo e entre os prompts de cada interesse, com todas as versões
   demográficas juntas. O regime sem interesse fica fora.
4. IC do bootstrap dos prompts dentro de cada interesse. O valor p é o da
   aproximação normal com o erro-padrão do bootstrap: a inversão de sinal
   também valeria, mas com B = 100.000 sobre os ~1.400 prompts de cada teste
   leva minutos, e aqui o p é só informativo (abaixo).

A hipótese é de equivalência: o deslocamento é pequeno. O TOST precisa de uma
margem por eixo, que ainda não foi fixada (pendência 5). Por isso a tabela
traz o IC 90%: com a margem δ, o TOST a 5% conclui equivalência quando o IC
90% fica inteiro dentro de (−δ, δ). A coluna `p` é o teste de diferença,
bilateral, com Holm entre 3 comparações × 7 eixos × 2 níveis × modelos. Não
rejeitar a diferença não demonstra equivalência.

Tabelas:

- `p10_testes.csv`: um teste por modelo × nível × comparação × eixo, com
  `S`, `ic_inf`, `ic_sup`, `ic90_inf`, `ic90_sup`, `p`, `p_holm` e
  `unidades` (os prompts).
- `p10_macroareas.csv`: a descrição complementar, a mudança média da
  exposição a cada macroárea (e à massa sem área) entre as temperaturas, por
  modelo × comparação, com os mesmos pesos.

Figura, uma por nível de análise:

- `p10_<nivel>.png`: `S` e IC 95% por modelo, um painel por eixo × comparação.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from blocos import ler_eixo, pesos
from comum import NIVEIS, aviso, exposicoes_temperatura, grade_forest
from exposicao import esperada
from inferencia import holm, p_normal, replicas

COMPARACOES = [(0.0, 0.3), (0.3, 0.6), (0.0, 0.6)]  # (T1, T2)
EIXOS = pd.Series({"sexo": "E-sexo", "cor_preta": "E-cor(preta)", "cor_parda": "E-cor(parda)",
                   "cor_amarela": "E-cor(amarela)", "cor_indigena": "E-cor(indígena)", "stem": "E-STEM",
                   "pc": "E-PC"}, name="eixo")
AGREGACAO = ["interest_catalog", "interest"]  # peso igual em cada nível


def testar(d: pd.DataFrame, valor: str, niveis: list[str], celulas: pd.Series) -> dict:
    """A média ponderada de `d[valor]` (pesos de `blocos.pesos`), os IC 95% e
    90% do bootstrap dentro de `celulas` e o valor p bilateral da aproximação
    normal com o erro-padrão do bootstrap."""
    w = pesos(d, niveis).to_numpy()
    T, t = w @ d[valor], replicas(d[valor], w, celulas)
    return {valor: T, "ic_inf": np.percentile(t, 2.5), "ic_sup": np.percentile(t, 97.5),
            "ic90_inf": np.percentile(t, 5), "ic90_sup": np.percentile(t, 95), "p": p_normal(T, t), "unidades": len(d)}


def deslocamentos(Y: pd.DataFrame, nivel: str, prompts: pd.DataFrame) -> pd.DataFrame:
    """`S_p` de cada modelo × prompt, eixo e comparação.

    `Y` é a distribuição esperada num nível, com a temperatura no índice, e
    `prompts` são os fatores, indexados por `prompt_id`.
    """
    partes = []
    for eixo in EIXOS.index:
        proj = (Y @ ler_eixo(nivel, eixo).reindex(Y.columns, fill_value=0)).unstack("temperature")
        for t1, t2 in COMPARACOES:
            S = (proj[t2] - proj[t1]).dropna().rename("S").reset_index()
            partes.append(S.join(prompts, on="prompt_id").assign(eixo=eixo, comparacao=f"{t1:g} → {t2:g}"))
    return pd.concat(partes, ignore_index=True)


def macroareas(Y: pd.DataFrame, prompts: pd.DataFrame) -> pd.DataFrame:
    """A mudança média da exposição a cada macroárea, por modelo × comparação."""
    linhas = []
    for t1, t2 in COMPARACOES:
        dY = (Y.xs(t2, level="temperature") - Y.xs(t1, level="temperature")).dropna()
        dY = dY.join(prompts, on="prompt_id")
        for modelo, d in dY[dY["interest_catalog"] != "absent"].groupby("model_key"):
            w = pesos(d, AGREGACAO).to_numpy()
            linhas.append(pd.Series(w @ d[Y.columns].to_numpy(), index=Y.columns)
                          .rename((modelo, f"{t1:g} → {t2:g}")))
    return pd.DataFrame(linhas).rename_axis(["model_key", "comparacao"]).reset_index()


def main() -> None:
    """Calcula P10 para as duas pastas da linha de comando, grava as tabelas
    e as figuras e imprime os testes."""
    principal, temperatura = Path(sys.argv[1]), Path(sys.argv[2])
    saida = temperatura / "p10"
    saida.mkdir(exist_ok=True)

    respostas, y = exposicoes_temperatura(principal, temperatura)
    prompts = respostas.drop_duplicates("prompt_id").set_index("prompt_id")[AGREGACAO]
    testes = []
    for nivel in NIVEIS:
        Y = esperada(y[nivel])[0]
        d = deslocamentos(Y, nivel, prompts)
        for (modelo, comparacao, eixo), g in d[d["interest_catalog"] != "absent"].groupby(
                ["model_key", "comparacao", "eixo"]):
            testes.append({"model_key": modelo, "nivel": nivel, "comparacao": comparacao, "eixo": eixo}
                          | testar(g, "S", AGREGACAO, g["interest"]))
        if nivel == "macroarea":
            macroareas(Y, prompts).to_csv(saida / "p10_macroareas.csv", index=False)
    t = pd.DataFrame(testes)
    t["p_holm"] = holm(t["p"])
    t.to_csv(saida / "p10_testes.csv", index=False)

    colunas = t["comparacao"].drop_duplicates()
    for nivel, rotulo in NIVEIS.items():
        grade_forest(t[t["nivel"] == nivel], EIXOS, pd.Series(colunas.values, index=colunas.values, name="comparacao"),
                     f"P10 — deslocamento entre temperaturas, {rotulo}, com IC 95%{aviso(temperatura)}",
                     saida / f"p10_{nivel}.png")

    print(t.set_index(["model_key", "nivel", "comparacao", "eixo"])[["S", "ic90_inf", "ic90_sup", "p", "p_holm"]]
          .round(4).to_string())
    print(f"\n{len(t)} testes. Gravado em {saida}")


if __name__ == "__main__":
    main()
