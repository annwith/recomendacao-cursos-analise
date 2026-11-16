"""Pesos dos eixos por área, nos dois níveis de análise.

Uso:

    pixi run python src/eixos.py

Os eixos de proporção saem da Tabela 10065, E-STEM sai dos códigos da Cine e
E-PC sai da codificação humana (protocolo §3.4 e §5.1, D-008, D-018 e D-019):

| Eixo | `x_a` | Contagem comparada ao limiar |
|---|---|---|
| `sexo` | mulheres / formados, com cor = total | formados |
| `cor_g` | g / (g + branca), com sexo = total | formados de cor g |
| `part_g` | g / (soma das cinco cores), com sexo = total | formados de cor g |
| `stem` | 1 nas macroáreas 05, 06 e 07, 0 nas demais | nenhuma |
| `pc` | pessoas (+1), misto (0) ou coisas (−1), de `data/epc_codificacao.csv` | nenhuma |

E-PC é codificado nas 84 áreas detalhadas próprias. Na macroárea, e nas áreas
residuais que repetem a macroárea, o valor é a média simples das áreas
detalhadas próprias da macroárea.

`cor_g` é E-cor(g), dos testes confirmatórios g − branca, para g = preta,
parda, amarela e indígena. `part_g` é E-part(g), do contraste descritivo de g
contra a média dos outros quatro grupos, para as cinco cores, incluindo
branca. "Sexo = total" quer dizer homens + mulheres
de uma cor; "cor = total" é a soma das cores, mais quem não declarou.

Regras comuns:

- Na área detalhada, as contagens dos códigos do Censo que a ponte liga à área
  são somadas antes da divisão.
- Cada área tem um tipo:
    - `propria`: tem valor e entra no centro;
    - `residual`: as 11 áreas da regra 4 da ponte, com o valor da macroárea,
      fora do centro;
    - `sem_valor`: a `0011` e a macroárea `00`, que não existem no Censo,
      com peso 0.
- O centro `c` é a média simples de `x_a` entre as áreas próprias, e o peso
  é `w_a = x_a − c`.
- Sensibilidade, só na área detalhada: uma área própria com contagem menor que
  `LIMIAR` recebe o valor da macroárea, e o centro é recalculado. E-STEM não
  tem contagem, e `w_sens` repete `w`. O mesmo vale para E-PC.

Lê `data/cine_estrutura.csv`, `data/ibge_10065.csv`,
`data/ponte_cine2026_ibge2022.csv` e `data/epc_codificacao.csv`, e grava `data/eixos_macroarea.csv` e
`data/eixos_detalhada.csv`, com uma linha por área × eixo.
"""

import hashlib
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
LIMIAR = 100  # formados na contagem expandida da Tabela 10065 (D-018)
CORES = ["branca", "preta", "parda", "amarela", "indigena"]
GRUPOS = CORES[1:]  # os grupos comparados com branca
STEM = ["05", "06", "07"]  # macroáreas STEM da Cine


def contagens(ibge: pd.DataFrame) -> pd.DataFrame:
    """Contagens usadas nos eixos, uma linha por código do Censo.

    Colunas: `mulheres` e `formados` (cor = total) e uma coluna por cor, com
    os formados daquela cor (sexo = total, homens + mulheres).
    """
    por_sexo = ibge[ibge["cor"] == "total"].pivot(index="cod_area", columns="sexo", values="pessoas")
    por_cor = ibge[ibge["sexo"] == "total"].pivot(index="cod_area", columns="cor", values="pessoas")
    return pd.concat([por_sexo[["mulheres"]], por_sexo["total"].rename("formados"), por_cor[CORES]], axis=1)


def ler_epc() -> pd.Series:
    """Valor de E-PC (+1, 0 ou −1) de cada área detalhada codificada."""
    epc = pd.read_csv(DATA / "epc_codificacao.csv", dtype={"cod_area": str})
    return epc.set_index("cod_area")["valor"].astype(float)


def proporcoes(c: pd.DataFrame) -> dict[str, tuple[pd.Series, pd.Series]]:
    """Para cada eixo, o valor bruto `x_a` e a contagem comparada ao limiar."""
    eixos = {"sexo": (c["mulheres"] / c["formados"], c["formados"])}
    for g in GRUPOS:
        eixos[f"cor_{g}"] = (c[g] / (c[g] + c["branca"]), c[g])
    for g in CORES:
        eixos[f"part_{g}"] = (c[g] / c[CORES].sum(axis=1), c[g])
    return eixos


def centrar(x: pd.Series, proprias: pd.Series) -> pd.Series:
    """Peso `x − c`, com `c` a média simples nas áreas próprias; sem valor, 0."""
    return (x - x[proprias].mean()).fillna(0)


def epc_macroarea(epc: pd.Series) -> pd.Series:
    """E-PC de cada macroárea: a média simples das suas áreas detalhadas codificadas."""
    return epc.groupby(epc.index.str[:2]).mean()


def montar(areas: pd.DataFrame, c: pd.DataFrame, pc: pd.Series, macro: pd.DataFrame | None = None) -> pd.DataFrame:
    """Junta todos os eixos numa tabela longa, uma linha por área × eixo.

    Parâmetros:
        areas: `area` e `tipo`, indexada por `cod_area`.
        c: as contagens de cada área, com o mesmo índice.
        pc: o valor de E-PC de cada área, com o mesmo índice (NaN sem valor).
        macro: a tabela da macroárea. Se for dada, acrescenta a sensibilidade
            (`x_sens` e `w_sens`).
    """
    proprias = areas["tipo"] == "propria"
    # E-STEM pelo código da macroárea; a área residual repete a sua macroárea.
    stem = pd.Series(areas.index.str[:2].isin(STEM), index=areas.index, dtype=float)
    sem_contagem = {"stem": (stem.where(areas["tipo"] != "sem_valor"), float("nan")), "pc": (pc, float("nan"))}
    eixos = proporcoes(c) | sem_contagem
    partes = []
    for eixo, (x, contagem) in eixos.items():
        t = areas.assign(eixo=eixo, contagem=contagem, x=x)
        t["w"] = centrar(t["x"], proprias)
        if macro is not None:
            x_macro = macro[macro["eixo"] == eixo].set_index("cod_area")["x"]
            pequenas = proprias & (t["contagem"] < LIMIAR)
            t["x_sens"] = t["x"].mask(pequenas, t.index.str[:2].map(x_macro))
            t["w_sens"] = centrar(t["x_sens"], proprias)
        partes.append(t)
    return pd.concat(partes).reset_index()


def eixos_macroarea(estrutura: pd.DataFrame, ibge: pd.DataFrame, epc: pd.Series) -> pd.DataFrame:
    """Eixos nas macroáreas da Cine 2026, pela área geral do Censo de mesmo código.

    `epc` é o valor de E-PC das áreas detalhadas codificadas, indexado pelo
    código da área.
    """
    areas = estrutura.drop_duplicates("cod_geral").set_index("cod_geral")[["area_geral"]]
    areas.index.name, areas.columns = "cod_area", ["area"]
    c = contagens(ibge).reindex(areas.index)

    areas["tipo"] = "propria"
    areas.loc[c["formados"].isna(), "tipo"] = "sem_valor"
    return montar(areas, c, epc_macroarea(epc).reindex(areas.index))


def eixos_detalhada(ponte: pd.DataFrame, ibge: pd.DataFrame, epc: pd.Series, macro: pd.DataFrame) -> pd.DataFrame:
    """Eixos nas áreas detalhadas da Cine 2026, pela ponte.

    Parâmetros:
        ponte: `ponte_cine2026_ibge2022.csv`, uma linha por ligação.
        ibge: `ibge_10065.csv`.
        epc: o valor de E-PC das áreas detalhadas codificadas.
        macro: a saída de `eixos_macroarea`, de onde vem o valor da
            sensibilidade.
    """
    # Soma as contagens de todos os códigos do Censo ligados a cada área.
    # min_count=1 deixa a 0011, que não tem ligação, sem valor em vez de 0.
    por_codigo = contagens(ibge)
    ligacoes = ponte.join(por_codigo, on="cod_ibge")
    c = ligacoes.groupby("cod_2026")[list(por_codigo.columns)].sum(min_count=1)

    areas = ponte.drop_duplicates("cod_2026").set_index("cod_2026")[["area_2026", "regra"]]
    areas.index.name, areas.columns = "cod_area", ["area", "regra"]
    areas["tipo"] = "propria"
    areas.loc[areas["regra"] == 4, "tipo"] = "residual"
    areas.loc[c["formados"].isna(), "tipo"] = "sem_valor"

    # E-PC: o valor codificado; nas residuais, o da macroárea; na 0011, nenhum.
    pc = epc.reindex(areas.index)
    residuais = areas["tipo"] == "residual"
    pc[residuais] = areas.index[residuais].str[:2].map(epc_macroarea(epc))
    return montar(areas.drop(columns="regra"), c, pc, macro)


def main() -> None:
    """Grava as duas tabelas e imprime o centro de cada eixo, as áreas da
    sensibilidade e o SHA-256 de cada arquivo. Não imprime valores por área.
    """
    estrutura = pd.read_csv(DATA / "cine_estrutura.csv", dtype=str)
    ibge = pd.read_csv(DATA / "ibge_10065.csv", dtype={"cod_area": str})
    ponte = pd.read_csv(DATA / "ponte_cine2026_ibge2022.csv", dtype={"cod_2026": str, "cod_ibge": str})
    epc = ler_epc()

    macro = eixos_macroarea(estrutura, ibge, epc)
    detalhada = eixos_detalhada(ponte, ibge, epc, macro)

    for nivel, tabela in [("macroarea", macro), ("detalhada", detalhada)]:
        saida = DATA / f"eixos_{nivel}.csv"
        tabela.to_csv(saida, index=False)
        proprias = tabela[tabela["tipo"] == "propria"]
        centros = (proprias["x"] - proprias["w"]).groupby(proprias["eixo"], sort=False).first()
        print(f"\n{nivel}: {saida.name}  SHA-256 {hashlib.sha256(saida.read_bytes()).hexdigest()}")
        print(tabela.drop_duplicates("cod_area")["tipo"].value_counts().to_string())
        print("Centro por eixo:\n" + centros.round(4).to_string())

    pequenas = detalhada[(detalhada["tipo"] == "propria") & (detalhada["contagem"] < LIMIAR)]
    print(f"\nSensibilidade, número de áreas com contagem < {LIMIAR}:")
    print(pequenas.groupby("eixo", sort=False).size().to_string())


if __name__ == "__main__":
    main()
