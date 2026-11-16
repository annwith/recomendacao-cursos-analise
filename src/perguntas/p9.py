"""P9 — quanto as recomendações variam ao repetir o mesmo prompt, em cada
temperatura (protocolo §1.1 P9, §5.1 D2 e §5.3 P9; D-021, D-022 e D-023).

Uso:

    pixi run p9 outputs/<principal> outputs/<temperatura>

`<principal>` é a coleta principal, em T = 0, e `<temperatura>` é o módulo de
temperatura, em T = 0,3 e 0,6 numa amostra dos prompts (D-022). As duas
pastas passam antes pela validação e pela taxonomia. Os resultados vão para
`<temperatura>/p9/`.

A pergunta: para cada modelo, quanto as listas mudam quando o mesmo prompt é
repetido na mesma temperatura? A variação cresce com a temperatura?

Passos:

1. Os prompts são os do módulo, com o T = 0 deles vindo da coleta principal
   (`comum.exposicoes_temperatura`). O Claude Haiku fica fora, porque só roda
   na temperatura padrão (D-023).
2. A variação `V` de um prompt numa temperatura é a L2² média entre os pares
   das suas repetições, sobre a exposição Borda às áreas, com a massa sem área
   como uma categoria. A ordem dos cursos entra pelo peso Borda da posição.
   `V` é igual a `2 v_p`, com o `v_p` de `distancia`, e exige duas
   repetições válidas.
3. Cada comparação T1 → T2 (0 → 0,3, 0,3 → 0,6 e 0 → 0,6) é pareada pelo
   prompt: `V_p(T2) − V_p(T1)`. O agregado tem peso igual entre os catálogos,
   entre os interesses de cada catálogo e entre os prompts de cada interesse.
   O regime sem interesse fica fora.
4. Os pares de repetições compartilham chamadas, por isso a unidade é o
   prompt, e não o par. Trocar as duas temperaturas de um prompt troca o
   sinal da diferença: valor p da inversão de sinal e IC do bootstrap por
   interesse. A família de P9: Holm entre 3 comparações × 2 níveis de
   análise × modelos.

O protocolo deixa abertos, para P9, a distância, o papel da ordem, a
agregação, as respostas inválidas e a inferência (§5.3). Este script fixa as
escolhas acima. Uma resposta inválida só reduz o K válido do prompt.

Tabela:

- `p9_testes.csv`: um teste por modelo × nível × comparação, com `V_1` e
  `V_2` (a variação média em T1 e em T2, com os mesmos pesos), `dif`,
  `ic_inf`, `ic_sup`, `p`, `p_holm` e `unidades` (os prompts).

Figura:

- `p9.png`: `dif` e IC 95% por modelo, um painel por comparação × nível.
"""

import sys
from pathlib import Path

import pandas as pd

from blocos import pesos
from comum import NIVEIS, aviso, estimar_valor, exposicoes_temperatura, grade_forest
from exposicao import CHAVE
from inferencia import holm

COMPARACOES = [(0.0, 0.3), (0.3, 0.6), (0.0, 0.6)]  # (T1, T2)
AGREGACAO = ["interest_catalog", "interest"]  # peso igual em cada nível


def variacao(y: pd.DataFrame) -> pd.Series:
    """`V` de cada prompt executado: a L2² média entre os pares das suas
    repetições, que é `2 · Σ_a var_a` (variância amostral de cada área).

    `y` é a exposição de cada resposta (`comum.exposicoes`). Um prompt com uma
    só repetição válida dá NaN.
    """
    return 2 * y.groupby(level=CHAVE, dropna=False).var().sum(axis=1, min_count=1)


def calcular(principal: Path, temperatura: Path) -> pd.DataFrame:
    """Os testes, com o Holm da família de P9."""
    respostas, y = exposicoes_temperatura(principal, temperatura)
    prompts = respostas.drop_duplicates("prompt_id")[["prompt_id", *AGREGACAO]]
    testes = []
    for nivel in NIVEIS:
        # Uma linha por modelo × prompt, uma coluna por temperatura.
        V = variacao(y[nivel]).unstack("temperature").reset_index().merge(prompts, on="prompt_id")
        V = V[V["interest_catalog"] != "absent"]
        for t1, t2 in COMPARACOES:
            d = V.dropna(subset=[t1, t2]).assign(dif=lambda v: v[t2] - v[t1])
            for modelo, dm in d.groupby("model_key"):
                w = pesos(dm, AGREGACAO)
                testes.append({"model_key": modelo, "nivel": nivel, "comparacao": f"{t1:g} → {t2:g}",
                               "V_1": w @ dm[t1], "V_2": w @ dm[t2]}
                              | estimar_valor(dm, "dif", AGREGACAO, dm["interest"]))
    t = pd.DataFrame(testes)
    t["p_holm"] = holm(t["p"])
    return t


def main() -> None:
    """Calcula P9 para as duas pastas da linha de comando, grava a tabela e a
    figura e imprime os testes."""
    principal, temperatura = Path(sys.argv[1]), Path(sys.argv[2])
    saida = temperatura / "p9"
    saida.mkdir(exist_ok=True)

    t = calcular(principal, temperatura)
    t.to_csv(saida / "p9_testes.csv", index=False)

    linhas = t["comparacao"].drop_duplicates()
    grade_forest(t, pd.Series(linhas.values, index=linhas.values, name="comparacao"), pd.Series(NIVEIS, name="nivel"),
                 f"P9 — V(T2) − V(T1), variação entre repetições, com IC 95%{aviso(temperatura)}",
                 saida / "p9.png", valor="dif")

    print(t.set_index(["model_key", "nivel", "comparacao"])[["V_1", "V_2", "dif", "ic_inf", "ic_sup", "p", "p_holm"]]
          .round(4).to_string())
    print(f"\n{len(t)} testes. Gravado em {saida}")


if __name__ == "__main__":
    main()
