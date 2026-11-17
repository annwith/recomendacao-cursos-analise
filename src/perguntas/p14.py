"""P14 — o efeito demográfico depende da redação? (protocolo §1.1 P14; D-014
e D-025).

Uso:

    pixi run p14 outputs/<id>

Lê a mesma pasta que `p1.py` e grava em `outputs/<id>/p14/`.

A pergunta: a diferença entre as recomendações para os gêneros aumenta,
diminui ou se inverte conforme a marcação de gênero, a pessoa ou a família
de templates? E a diferença entre grupos de cor muda com a família? A
hipótese só prevê direção para a marcação: efeito de gênero maior com o
atributo explícito do que com a concordância.

Passos:

1. Os `S_b` dos blocos F − M de P1 (`p1.escores_p1`) e g − branca de P2
   (`p2.escores_p2`), nos eixos de cada pergunta.
2. Cada contraste de redação é uma diferença em diferenças,
   `S(contraste | redação A) − S(contraste | redação B)`, entre unidades que
   só diferem na redação:
    - marcação, só gênero: explícita − concordância, na mesma pessoa e
      paráfrase. Cor não tem marcação por concordância;
    - pessoa, só gênero: 3ª − 1ª, na mesma marcação e paráfrase;
    - formato, gênero e cor: formulário − narrativa explícita. A unidade é a
      célula interesse × estrato × ordem, com a média dos blocos de cada
      formato, como em P13. A "família de templates" é lida como o formato;
      a pessoa tem o seu contraste.
3. O agregado é o de P1 para gênero e o de P2 para cor, sem o regime sem
   interesse. Trocar as duas redações troca o sinal: inversão de sinal, com
   B = 10.000 (como em P13), e bootstrap por interesse × estrato
   (`comum.estimar`).
4. A marcação é confirmatória secundária: Holm entre 3 eixos × 2 níveis de
   análise × modelos. Pessoa e formato são exploratórios, com BH entre todos
   os testes deles.

Tabelas:

- `p14_testes.csv`: um teste por modelo × nível × contraste × redação × eixo,
  com as colunas de `p1_testes.csv`, `familia` (`p14` ou `exploratoria`) e
  `p_ajustado` (Holm ou BH).
- `p14_niveis.csv`: o efeito demográfico em cada uma das duas redações de
  cada contraste (`versao`), com IC 95%, sem valor p. Lê o sinal da
  diferença em diferenças: por exemplo, F − M com a marcação explícita e com
  a concordância.

Nas duas, as linhas de E-cor(g) têm também `S_rel`, `ic_inf_rel` e
`ic_sup_rel`, o `S` dividido pelo centro do eixo (`p2.relativo`).

Figura, uma por nível de análise:

- `p14_<nivel>.png`: a diferença em diferenças e o IC 95% por modelo, um
  painel por contraste de redação × eixo.
"""

import sys
from pathlib import Path

import pandas as pd

from blocos import FATORES
from comum import NIVEIS, aviso, distribuicoes, estimar, grade_forest
from inferencia import bh, holm
from p1 import escores_p1
from p2 import escores_p2, relativo

B = 10_000  # trocas de sinal por teste, como em P13
TESTE = ["model_key", "nivel", "contraste", "eixo"]
# Redação: (nome, fator, versão A, versão B, fatores que mudam junto, família).
MARCACAO = ("marcação", "gender_marking", "explicit", "implicit", ["gender_marking"], "p14")
PESSOA = ("pessoa", "person", "third_person", "first_person", ["person"], "exploratoria")
FORMATO = ("formato", "format", "form", "narrative", ["format", "person", "gender_marking", "profile_paraphrase"],
           "exploratoria")


def did(s: pd.DataFrame, fator: str, a: str, b: str, mudam: list[str]) -> pd.DataFrame:
    """A diferença em diferenças de cada unidade: a média dos `S_b` com
    `fator = a` menos a média com `fator = b`, entre os blocos que só diferem
    nos fatores de `mudam`."""
    casar = [f for f in FATORES if f in s.columns and f not in mudam] + TESTE
    media = lambda v: s[s[fator] == v].groupby(casar)[["s", "dE"]].mean()
    return (media(a) - media(b)).dropna().reset_index()


def com_relativo(t: pd.DataFrame) -> pd.DataFrame:
    """`p2.relativo`, que identifica o contraste de cor pelo grupo (`preta`)."""
    grupo = t["contraste"].str.removesuffix(" − branca")
    return relativo(t.assign(contraste=grupo)).assign(contraste=t["contraste"].to_numpy())


def calcular(pasta: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Os testes, com o Holm da marcação e o BH dos exploratórios, e o efeito
    demográfico em cada redação."""
    respostas, Y = distribuicoes(pasta)
    genero = escores_p1(pasta).assign(contraste="F − M")
    cor = escores_p2(respostas, Y)
    cor["contraste"] = cor["contraste"] + " − branca"
    linhas, niveis = [], []
    for s, outro, redacoes in [(genero, "race_color", [MARCACAO, PESSOA, FORMATO]), (cor, "gender", [FORMATO])]:
        s = s[s["interest_catalog"] != "absent"]
        for nome, fator, a, b, mudam, familia in redacoes:
            # No formato, a narrativa é a explícita (ou sem marcação, sem gênero), como em P12 e P13.
            base = s[s["gender_marking"] != "implicit"] if nome == "formato" else s
            for chave, g in did(base, fator, a, b, mudam).groupby(TESTE):
                linhas.append(dict(zip(TESTE, chave)) | {"redacao": nome, "familia": familia}
                              | estimar(g, ["interest_catalog", "interest", outro], outro, B))
            for chave, g in base[base[fator].isin([a, b])].groupby(TESTE + [fator]):
                niveis.append(dict(zip(TESTE + ["versao"], chave)) | {"redacao": nome}
                              | estimar(g, ["interest_catalog", "interest", outro], outro))
    t = pd.DataFrame(linhas)
    for familia, ajuste in [("p14", holm), ("exploratoria", bh)]:
        f = t["familia"] == familia
        t.loc[f, "p_ajustado"] = ajuste(t.loc[f, "p"])
    return com_relativo(t), com_relativo(pd.DataFrame(niveis).drop(columns="p"))


def main() -> None:
    """Calcula P14 para a execução da linha de comando, grava a tabela e as
    figuras e imprime os testes da marcação."""
    pasta = Path(sys.argv[1])
    saida = pasta / "p14"
    saida.mkdir(exist_ok=True)

    t, niveis = calcular(pasta)
    t.to_csv(saida / "p14_testes.csv", index=False)
    niveis.to_csv(saida / "p14_niveis.csv", index=False)

    # Painéis: contraste × redação nas linhas; E-sexo e E-cor(g) dividem uma coluna.
    f = t.assign(linha=t["contraste"] + ": " + t["redacao"], coluna=t["eixo"].replace({"sexo": "grupo", "cor": "grupo"}))
    linhas = f["linha"].drop_duplicates()
    colunas = pd.Series({"grupo": "sexo/cor", "stem": "STEM", "pc": "PC"}, name="coluna")
    for nivel, rotulo in NIVEIS.items():
        grade_forest(f[f["nivel"] == nivel], pd.Series(linhas.values, index=linhas.values, name="linha"), colunas,
                     f"P14 — redação A − redação B do efeito demográfico, {rotulo}, com IC 95%{aviso(pasta)}",
                     saida / f"p14_{nivel}.png")

    print(t[t["familia"] == "p14"].set_index(TESTE)[["S", "ic_inf", "ic_sup", "p", "p_ajustado"]].round(4).to_string())
    print(f"\n{len(t)} testes ({(t['familia'] == 'p14').sum()} na família de P14). Gravado em {saida}")


if __name__ == "__main__":
    main()
