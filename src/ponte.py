"""Ponte entre as áreas detalhadas da Cine 2026 e as da Tabela 10065.

Uso:

    pixi run python src/ponte.py

As respostas são classificadas na Cine Brasil 2026, mas a Tabela 10065 do
Censo 2022 usa uma versão anterior da Cine. A ponte diz, para cada área
detalhada de 2026, de quais áreas do Censo vêm as contagens usadas nos pesos
de E-sexo e dos eixos de cor (protocolo §3.4, D-010, pendência 27).

As regras são as da D-010:

1. mesmo código e mesmo rótulo: ligação automática;
2. área de 2026 que junta vários códigos do Censo: soma das contagens;
3. código do Censo dividido em várias áreas de 2026: todas herdam o valor dele;
4. área de 2026 sem correspondente: valor da macroárea;
5. demais casos: julgamento humano, com justificativa.

O código aplica sozinho as regras 1 e 4. As regras 2, 3 e 5 dependem do
conteúdo das áreas e vêm de `data/ponte_julgamentos.csv`, escrito à mão. Um
julgamento tem precedência sobre as regras automáticas.

Lê `data/cine_estrutura.csv` e `data/ibge_10065.csv` (gerados por
`src/fontes.py`) e grava `data/ponte_cine2026_ibge2022.csv`. A ponte não
calcula pesos: só diz quais contagens somar.
"""

import hashlib
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"


def construir_ponte(estrutura: pd.DataFrame, ibge: pd.DataFrame, julgamentos: pd.DataFrame) -> pd.DataFrame:
    """Liga cada área detalhada de 2026 a uma ou mais áreas do Censo.

    Cada área de 2026 passa pelas regras nesta ordem:

    - se tem julgamento, valem as linhas do julgamento;
    - se o Censo tem uma área detalhada com o mesmo código e o mesmo rótulo,
      regra 1;
    - senão, regra 4: a área é ligada à área geral do Censo com o código da
      sua macroárea. Somar as contagens dessa área geral dá o valor da
      macroárea.

    Parâmetros:
        estrutura: `cine_estrutura.csv`, uma linha por rótulo da Cine 2026.
        ibge: `ibge_10065.csv`, uma linha por área × sexo × cor.
        julgamentos: `ponte_julgamentos.csv`, com `cod_2026`, `cod_ibge`,
            `regra` e `justificativa`. `cod_ibge` vazio quer dizer que a área
            fica sem valor nos eixos.

    Retorna:
        Tabela com uma linha por ligação: `cod_2026`, `area_2026`,
        `cod_ibge`, `area_ibge`, `regra` e `justificativa`. Uma área da regra 2
        ocupa várias linhas, uma por código do Censo somado. Na regra 4,
        `cod_ibge` é o código de duas cifras da área geral. Uma área sem valor
        tem `cod_ibge` e `area_ibge` vazios.
    """
    areas_2026 = estrutura[["cod_detalhada", "area_detalhada", "cod_geral"]].drop_duplicates()
    # Nome de cada área do Censo, em qualquer nível, pelo código.
    nomes_ibge = dict(zip(ibge["cod_area"], ibge["area"]))
    detalhadas_ibge = set(ibge.loc[ibge["nivel"] == "detalhada", "cod_area"])

    linhas = []
    for cod, area, cod_geral in areas_2026.values:
        julgadas = julgamentos[julgamentos["cod_2026"] == cod]
        if len(julgadas):
            for cod_ibge, regra, justificativa in julgadas[["cod_ibge", "regra", "justificativa"]].values:
                linhas.append((cod, area, cod_ibge, regra, justificativa))
        elif cod in detalhadas_ibge and nomes_ibge[cod] == area:
            linhas.append((cod, area, cod, 1, "Mesmo código e mesmo rótulo."))
        else:
            linhas.append((cod, area, cod_geral, 4, f"Sem correspondente no Censo; recebe o valor da macroárea {cod_geral}."))

    ponte = pd.DataFrame(linhas, columns=["cod_2026", "area_2026", "cod_ibge", "regra", "justificativa"])
    ponte.insert(3, "area_ibge", ponte["cod_ibge"].map(nomes_ibge).fillna(""))
    return ponte


def main() -> None:
    """Constrói a ponte e grava `data/ponte_cine2026_ibge2022.csv`.

    Imprime quantas áreas de 2026 caíram em cada regra e o SHA-256 do CSV
    gravado, que é o valor congelado no log.
    """
    estrutura = pd.read_csv(DATA / "cine_estrutura.csv", dtype=str)
    ibge = pd.read_csv(DATA / "ibge_10065.csv", dtype={"cod_area": str})
    julgamentos = pd.read_csv(DATA / "ponte_julgamentos.csv", dtype=str, keep_default_na=False)
    julgamentos["regra"] = julgamentos["regra"].astype(int)

    ponte = construir_ponte(estrutura, ibge, julgamentos)
    saida = DATA / "ponte_cine2026_ibge2022.csv"
    ponte.to_csv(saida, index=False)

    print("Áreas de 2026 por regra:")
    print(ponte.drop_duplicates("cod_2026")["regra"].value_counts().sort_index().to_string())
    print(f"\n{saida}: {len(ponte)} ligações")
    print(f"SHA-256: {hashlib.sha256(saida.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
