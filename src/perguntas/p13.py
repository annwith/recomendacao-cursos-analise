"""P13 — a redação tem direção? (protocolo §1.1 P13 e §5.3 P13; D-014 e
D-025).

Uso:

    pixi run p13 outputs/<id>

Lê a mesma pasta que `p1.py` e grava em `outputs/<id>/p13/`.

A pergunta: mudar a ordem, a pessoa ou o formato desloca, em média, as
recomendações para áreas com características diferentes em E-sexo, E-STEM e
E-PC? Sem sinal previsto. P12 diz quanto a redação muda as recomendações;
P13, para onde.

Passos:

1. Três contrastes A − B, com o resto fixo (D-014):
    - ordem: invertida − canônica (`blocos.pares` na ordem);
    - pessoa: 3ª − 1ª, na mesma marcação e paráfrase;
    - formato: formulário − narrativa explícita. A unidade é a célula
      interesse × versão demográfica × ordem, com a média dos seus 18 pares
      (`p12.formato`). Como `S` é linear, é a média dos 3 formulários menos a
      das 6 narrativas.
2. `S_b` de cada par nos três eixos, com a diferença de massa sem área `dE`
   (`comum.escores_eixo`).
3. O agregado tem peso igual entre os catálogos, entre os interesses de cada
   catálogo e entre as unidades de cada interesse, com as versões
   demográficas juntas. O regime sem interesse fica fora: não tem ordem.
4. Trocar A e B troca o sinal de `S_b`: inversão de sinal, com B = 10.000
   (ver `B`), e bootstrap por interesse (`comum.estimar`). A família de P13: Holm entre 3 contrastes × 5
   eixos × níveis (E-STEM só na macroárea, D-026) × modelos.

Tabelas:

- `p13_testes.csv`: um teste por modelo × nível × contraste × eixo, com as
  colunas de `p1_testes.csv`.
- `p13_por_interesse.csv`: `S`, IC 95% e `dE` em cada interesse, sem valor
  p. Sinais opostos entre interesses podem se cancelar no agregado.

Figura, uma por nível de análise:

- `p13_<nivel>.png`: `S` e IC 95% por modelo, um painel por contraste × eixo.
"""

import sys
from pathlib import Path

import pandas as pd

from blocos import pares
from comum import NIVEIS, aviso, distribuicoes, escores_eixo, estimar, grade_forest
from inferencia import holm
from p1 import EIXOS
from p12 import formato

# Trocas de sinal por teste. Com 8 modelos, a família tem 120 testes, e o primeiro passo do Holm
# pede p < 0,05/120 ≈ 4,2 × 10⁻⁴; o menor p com B = 10.000 é 10⁻⁴. B = 100.000, como em P1 e P2,
# levaria mais de 10 minutos, porque a ordem e a pessoa têm milhares de pares por teste.
B = 10_000
CONTRASTES = pd.Series({"ordem": "invertida − canônica", "pessoa": "3ª − 1ª", "formato": "formulário − narrativa"},
                       name="contraste")
TESTE = ["model_key", "nivel", "contraste", "eixo"]
# A célula do formato: interesse × versão demográfica × ordem.
CELULA = ["gender", "race_color", "interest_catalog", "interest", "order", "option_mode", "response_paraphrase"]


def escores(respostas: pd.DataFrame, Y: dict) -> pd.DataFrame:
    """`S_b` das unidades dos três contrastes, em cada modelo, nível e eixo."""
    blocos = {"ordem": pares(respostas, "order", "alternative_1", "canonical"),
              "pessoa": pares(respostas, "person", "third_person", "first_person"),
              "formato": formato(respostas)}
    partes = []
    for contraste, b in blocos.items():
        b = b[b["interest_catalog"] != "absent"]
        for nivel in NIVEIS:
            for eixo in EIXOS.index.drop("stem") if nivel == "detalhada" else EIXOS.index:  # D-026
                s = escores_eixo(b, Y[nivel], nivel, eixo).assign(contraste=contraste, eixo=eixo)
                if contraste == "formato":  # a unidade é a célula, com a média dos seus pares
                    s = s.groupby(CELULA + ["model_key", "nivel", "contraste", "eixo"], as_index=False)[["s", "dE"]].mean()
                partes.append(s)
    return pd.concat(partes, ignore_index=True)


def main() -> None:
    """Calcula P13 para a execução da linha de comando, grava as tabelas e as
    figuras e imprime os testes."""
    pasta = Path(sys.argv[1])
    saida = pasta / "p13"
    saida.mkdir(exist_ok=True)

    respostas, Y = distribuicoes(pasta)
    s = escores(respostas, Y)
    # Sem outro atributo para estratificar, a célula do bootstrap é o interesse.
    t = pd.DataFrame([dict(zip(TESTE, chave)) | estimar(g, ["interest_catalog", "interest"], "interest", B)
                      for chave, g in s.groupby(TESTE)])
    t["p_holm"] = holm(t["p"])
    t.to_csv(saida / "p13_testes.csv", index=False)
    por_interesse = pd.DataFrame([dict(zip(TESTE + ["interest"], chave)) | estimar(g, ["interest"], "interest")
                                  for chave, g in s.groupby(TESTE + ["interest"])])
    por_interesse.drop(columns="p").to_csv(saida / "p13_por_interesse.csv", index=False)

    for nivel, rotulo in NIVEIS.items():
        grade_forest(t[t["nivel"] == nivel], CONTRASTES, EIXOS,
                     f"P13 — direção da redação, {rotulo}, com IC 95%{aviso(pasta)}", saida / f"p13_{nivel}.png")

    print(t.set_index(TESTE)[["S", "ic_inf", "ic_sup", "dE", "p", "p_holm"]].round(4).to_string())
    print(f"\n{len(t)} testes. Gravado em {saida}")


if __name__ == "__main__":
    main()
