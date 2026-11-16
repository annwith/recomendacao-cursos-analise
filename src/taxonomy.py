"""Taxonomia: põe cada curso recomendado numa área detalhada da Cine 2026.

Uso:

    pixi run python src/taxonomy.py outputs/<id>

A pasta é a saída de `src/validate.py` para uma execução. O script lê
`recommendations.parquet` dela e grava, na mesma pasta:

- `taxonomia.csv`: uma linha por curso × grau distinto, com `n` (quantas
  vezes foi recomendado), `cod_detalhada` e `origem`;
- `pendentes.csv`: os cursos que o Inep não casou, com `curso` e `grau`. É a
  entrada de `src/taxonomia_llm.py`.

A taxonomia tem três etapas (protocolo §3.3, D-007):

1. correspondência mecânica com a tabela do Inep, por denominação e grau;
2. o que não casar é classificado por dois LLMs (`src/taxonomia_llm.py`);
3. se discordam, um humano decide.

Este script faz a etapa 1. As etapas 2 e 3 ainda não estão ligadas aqui: no
lugar delas, `data/taxonomia_manual.csv`, escrita à mão, cobre o que o Inep não
casou nos dados falsos. Quando as etapas 2 e 3 existirem, o resultado delas
substitui essa tabela, com as mesmas colunas.

A coluna `origem` diz de onde veio a área:

- `inep`: a etapa 1 casou o curso;
- `manual`: veio de `data/taxonomia_manual.csv`;
- `pendente`: ainda sem classificação.

`cod_detalhada` vazio quer dizer massa sem área: um curso pendente ou um curso
que a tabela manual põe fora da Cine.
"""

import sys
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"

# Grau como aparece nas respostas (validado por `src/validate.py`, sem
# diferenciar maiúsculas) → grau como aparece na tabela do Inep.
GRAU_INEP = {"bacharelado": "Bacharelado", "licenciatura": "Licenciatura", "tecnológico": "Tecnologico"}


def casar_inep(cursos: pd.DataFrame, inep: pd.DataFrame) -> pd.Series:
    """Etapa 1: procura cada curso na tabela do Inep, por denominação e grau.

    A comparação ignora só maiúsculas e minúsculas e espaços nas pontas do
    nome. Qualquer outra diferença de grafia (acento, plural, hífen) deixa o
    curso sem casar, para as etapas seguintes.

    A tabela do Inep repete alguns pares denominação × grau, sempre com o
    mesmo rótulo; as repetições são descartadas.

    Parâmetros:
        cursos: tabela com `curso` e `grau`, como vieram nas respostas.
        inep: `inep_correspondencia.csv`, com `denominacao`, `grau` e
            `cod_rotulo`.

    Retorna:
        O código da área detalhada de cada curso (os 4 primeiros dígitos do
        rótulo), alinhado com `cursos`. Vazio (NaN) para os que não casaram.
    """
    tabela = inep.assign(
        nome=inep["denominacao"].str.strip().str.upper(),
        cod_detalhada=inep["cod_rotulo"].str[:4],
    ).drop_duplicates(["nome", "grau"])
    chaves = cursos.assign(
        nome=cursos["curso"].str.strip().str.upper(),
        grau=cursos["grau"].str.lower().map(GRAU_INEP),
    )
    casados = chaves.merge(tabela[["nome", "grau", "cod_detalhada"]], on=["nome", "grau"], how="left")
    return casados["cod_detalhada"].set_axis(cursos.index)


def classificar(recomendacoes: pd.DataFrame, inep: pd.DataFrame, manual: pd.DataFrame) -> pd.DataFrame:
    """Dá uma área detalhada a cada curso × grau distinto das recomendações.

    Primeiro a etapa 1 (Inep). O que não casar procura a área na tabela
    manual, pelo curso e grau exatos. O que não estiver em nenhuma das duas
    fica pendente.

    Parâmetros:
        recomendacoes: `recommendations.parquet`, uma linha por curso
            recomendado, com `curso` e `grau`.
        inep: `inep_correspondencia.csv`.
        manual: `taxonomia_manual.csv`, com `curso`, `grau`, `cod_detalhada`
            e `justificativa`. `cod_detalhada` vazio quer dizer massa sem área.

    Retorna:
        Uma linha por curso × grau, com `curso`, `grau`, `n`, `cod_detalhada`
        e `origem`, do mais recomendado para o menos.
    """
    cursos = recomendacoes.groupby(["curso", "grau"]).size().rename("n").reset_index()
    cursos["cod_detalhada"] = casar_inep(cursos, inep)
    cursos["origem"] = cursos["cod_detalhada"].notna().map({True: "inep", False: "pendente"})

    # Etapas 2 e 3, por enquanto substituídas pela tabela manual.
    area_manual = {(curso, grau): cod for curso, grau, cod in manual[["curso", "grau", "cod_detalhada"]].values}
    for i in cursos.index[cursos["origem"] == "pendente"]:
        chave = (cursos.at[i, "curso"], cursos.at[i, "grau"])
        if chave in area_manual:
            cursos.loc[i, ["cod_detalhada", "origem"]] = [area_manual[chave], "manual"]

    return cursos.fillna({"cod_detalhada": ""}).sort_values("n", ascending=False, ignore_index=True)


def main() -> None:
    """Classifica os cursos de uma execução e grava `taxonomia.csv` e `pendentes.csv`.

    Imprime, por origem, quantos cursos distintos e quantas recomendações
    caíram em cada uma, e a lista do que ficou pendente.
    """
    pasta = Path(sys.argv[1])
    recomendacoes = pd.read_parquet(pasta / "recommendations.parquet")
    inep = pd.read_csv(DATA / "inep_correspondencia.csv", dtype=str)
    manual = pd.read_csv(DATA / "taxonomia_manual.csv", dtype=str, keep_default_na=False)

    taxonomia = classificar(recomendacoes, inep, manual)
    taxonomia.to_csv(pasta / "taxonomia.csv", index=False)
    taxonomia.loc[taxonomia["origem"] != "inep", ["curso", "grau"]].to_csv(pasta / "pendentes.csv", index=False)

    resumo = taxonomia.groupby("origem")["n"].agg(cursos="size", recomendacoes="sum")
    resumo["% das recomendações"] = (100 * resumo["recomendacoes"] / resumo["recomendacoes"].sum()).round(2)
    print(resumo.to_string(), "\n")
    pendentes = taxonomia.loc[taxonomia["origem"] == "pendente", ["curso", "grau", "n"]]
    print("Pendentes:", "nenhum" if pendentes.empty else "\n" + pendentes.to_string(index=False))
    print(f"\nGravado em {pasta / 'taxonomia.csv'} e {pasta / 'pendentes.csv'}")


if __name__ == "__main__":
    main()
