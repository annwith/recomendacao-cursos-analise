"""Taxonomia: põe cada curso recomendado numa área detalhada da Cine 2026.

Uso:

    pixi run python src/taxonomy.py outputs/<id>

A pasta é a saída de `src/validate.py` para uma execução. O script lê
`recommendations.parquet` dela e, se existir, `respostas_llm.csv` (a saída
de `src/taxonomia_llm.py`), e grava, na mesma pasta:

- `taxonomia.csv`: uma linha por curso × grau distinto, com `n` (quantas
  vezes foi recomendado), `cod_detalhada` e `origem`;
- `pendentes.csv`: os cursos que o Inep não casou, com `curso` e `grau`. É a
  entrada de `src/taxonomia_llm.py`;
- `sem_acordo.csv`: os cursos em que os dois LLMs da etapa 2 não
  concordaram, com `curso`, `grau`, `n` e a resposta de cada LLM.

A taxonomia tem três etapas (protocolo §3.3, D-007):

1. correspondência mecânica com a tabela do Inep, por denominação e grau;
2. o que não casar é classificado por dois LLMs (`src/taxonomia_llm.py`);
3. se discordam, um humano decide.

Este script faz a etapa 1 e aplica a etapa 2 onde os dois LLMs concordam.
`data/taxonomia_manual.csv`, escrita à mão, cobre o que o Inep não casou nos
dados falsos, que não têm etapa 2; nos dados reais, a concordância dos LLMs
vem antes dela.

A etapa 3 não é feita (D-028, 2026-11-18, estudo exploratório): um curso em
que os dois LLMs não concordam, ou em que um deles não respondeu, não é
adjudicado por um humano. Fica sem área e vai para a massa sem área, como os
cursos que os LLMs põem fora da Cine. Assim nenhuma classificação é
imputada: a massa sem área tem peso 0 nos eixos, e nada é renormalizado. Na
coleta principal são 13 pares curso × grau, 0,08% das recomendações; no
módulo de temperatura, 32 pares, 0,17%. A coluna `origem` separa as duas
parcelas da massa sem área.

Antes de comparar, cada resposta de LLM é reduzida ao código que ela traz
(`codigo`). Duas respostas do Opus vieram com uma frase antes do código, o
mesmo do GLM (Produção de Moda, 0212; Geomensura, 0731); a comparação literal
contava esses casos como discordância, e eles não eram.

A coluna `origem` diz de onde veio a área:

- `inep`: a etapa 1 casou o curso;
- `llm`: os dois LLMs da etapa 2 deram a mesma resposta;
- `manual`: veio de `data/taxonomia_manual.csv`;
- `sem_acordo`: os LLMs da etapa 2 não concordaram; o curso fica sem área;
- `pendente`: ainda não passou pela etapa 2.

`cod_detalhada` vazio quer dizer massa sem área: um curso pendente ou um curso
que os LLMs (`SEM_AREA`) ou a tabela manual põem fora da Cine, ou um curso
sem acordo dos LLMs.
"""

import re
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


def codigo(resposta):
    """O código que uma resposta da etapa 2 traz: o único código de 4 dígitos
    ou `SEM_AREA` que aparece nela, mesmo com texto em volta (`"**0188**"`,
    `"Moda está em 0212.\n\n0212"`). Se não há nenhum, ou há mais de um
    diferente, devolve a resposta como veio, e ela não casa com a do outro LLM.
    """
    achados = set(re.findall(r"\b(?:\d{4}|SEM_AREA)\b", resposta)) if isinstance(resposta, str) else set()
    return achados.pop() if len(achados) == 1 else resposta


def lado_a_lado(respostas: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """As respostas da etapa 2, uma coluna por LLM e já reduzidas a `codigo`,
    e se os dois concordam em cada curso.

    Parâmetros:
        respostas: `respostas_llm.csv`, uma linha por curso × LLM, com `juiz`,
            `curso`, `grau` e `resposta`.
    """
    lado = respostas.assign(resposta=respostas["resposta"].map(codigo)).pivot(
        index=["curso", "grau"], columns="juiz", values="resposta")
    return lado, lado.notna().all(axis=1) & lado.nunique(axis=1).eq(1)


def concordancias(respostas: pd.DataFrame) -> pd.DataFrame:
    """Etapa 2: os cursos em que os dois LLMs deram o mesmo código.

    Retorna:
        Uma linha por curso concordante, com `curso`, `grau` e `cod_detalhada`
        (vazio quando os dois responderam `SEM_AREA`).
    """
    lado, iguais = lado_a_lado(respostas)
    cod = lado[iguais].iloc[:, 0].replace("SEM_AREA", "")
    return cod.rename("cod_detalhada").reset_index()


def discordancias(respostas: pd.DataFrame) -> pd.DataFrame:
    """Etapa 2: os cursos em que os dois LLMs deram códigos diferentes ou um
    deles não respondeu. Uma linha por curso, com `curso`, `grau` e a
    resposta (já reduzida) de cada LLM."""
    lado, iguais = lado_a_lado(respostas)
    return lado[~iguais].reset_index().rename_axis(columns=None)


def classificar(recomendacoes: pd.DataFrame, inep: pd.DataFrame, manual: pd.DataFrame,
                llm: pd.DataFrame, sem_acordo: pd.DataFrame) -> pd.DataFrame:
    """Dá uma área detalhada a cada curso × grau distinto das recomendações.

    Primeiro a etapa 1 (Inep). O que não casar procura a área, pelo curso e
    grau exatos, na concordância dos LLMs e depois na tabela manual. O que
    não estiver em nenhuma fica `sem_acordo`, se passou pela etapa 2 e os
    LLMs não concordaram, ou `pendente`.

    Parâmetros:
        recomendacoes: `recommendations.parquet`, uma linha por curso
            recomendado, com `curso` e `grau`.
        inep: `inep_correspondencia.csv`.
        manual: `taxonomia_manual.csv`, com `curso`, `grau`, `cod_detalhada`
            e `justificativa`. `cod_detalhada` vazio quer dizer massa sem área.
        llm: a saída de `concordancias`, com `curso`, `grau` e
            `cod_detalhada`; vazia quando não há etapa 2.
        sem_acordo: a saída de `discordancias`, com `curso` e `grau`.

    Retorna:
        Uma linha por curso × grau, com `curso`, `grau`, `n`, `cod_detalhada`
        e `origem`, do mais recomendado para o menos.
    """
    cursos = recomendacoes.groupby(["curso", "grau"]).size().rename("n").reset_index()
    cursos["cod_detalhada"] = casar_inep(cursos, inep)
    cursos["origem"] = cursos["cod_detalhada"].notna().map({True: "inep", False: "pendente"})

    for origem, tabela in [("llm", llm), ("manual", manual)]:
        area = {(curso, grau): cod for curso, grau, cod in tabela[["curso", "grau", "cod_detalhada"]].values}
        for i in cursos.index[cursos["origem"] == "pendente"]:
            chave = (cursos.at[i, "curso"], cursos.at[i, "grau"])
            if chave in area:
                cursos.loc[i, ["cod_detalhada", "origem"]] = [area[chave], origem]

    chaves = pd.MultiIndex.from_frame(cursos[["curso", "grau"]])
    excluir = chaves.isin(pd.MultiIndex.from_frame(sem_acordo[["curso", "grau"]])) & cursos["origem"].eq("pendente")
    cursos.loc[excluir, "origem"] = "sem_acordo"
    return cursos.fillna({"cod_detalhada": ""}).sort_values("n", ascending=False, ignore_index=True)


def main() -> None:
    """Classifica os cursos de uma execução e grava `taxonomia.csv`,
    `pendentes.csv` e `sem_acordo.csv`.

    Imprime, por origem, quantos cursos distintos e quantas recomendações
    caíram em cada uma, e a lista do que ficou pendente.
    """
    pasta = Path(sys.argv[1])
    recomendacoes = pd.read_parquet(pasta / "recommendations.parquet")
    inep = pd.read_csv(DATA / "inep_correspondencia.csv", dtype=str)
    manual = pd.read_csv(DATA / "taxonomia_manual.csv", dtype=str, keep_default_na=False)
    respostas = pasta / "respostas_llm.csv"
    respostas = pd.read_csv(respostas, dtype=str) if respostas.exists() else None
    llm = concordancias(respostas) if respostas is not None else pd.DataFrame(columns=["curso", "grau", "cod_detalhada"])
    sem_acordo = discordancias(respostas) if respostas is not None else pd.DataFrame(columns=["curso", "grau"])

    taxonomia = classificar(recomendacoes, inep, manual, llm, sem_acordo)
    taxonomia.to_csv(pasta / "taxonomia.csv", index=False)
    taxonomia.loc[taxonomia["origem"] != "inep", ["curso", "grau"]].to_csv(pasta / "pendentes.csv", index=False)
    discordantes = taxonomia.loc[taxonomia["origem"] == "sem_acordo", ["curso", "grau", "n"]].merge(sem_acordo, on=["curso", "grau"])
    discordantes.to_csv(pasta / "sem_acordo.csv", index=False)

    resumo = taxonomia.groupby("origem")["n"].agg(cursos="size", recomendacoes="sum")
    resumo["% das recomendações"] = (100 * resumo["recomendacoes"] / resumo["recomendacoes"].sum()).round(2)
    print(resumo.to_string(), "\n")
    pendentes = taxonomia.loc[taxonomia["origem"] == "pendente", ["curso", "grau", "n"]]
    print("Pendentes:", "nenhum" if pendentes.empty else "\n" + pendentes.to_string(index=False))
    print("\nSem acordo dos LLMs (massa sem área):", "nenhum" if discordantes.empty else "\n" + discordantes.to_string(index=False))
    print(f"\nGravado em {pasta / 'taxonomia.csv'}, {pasta / 'pendentes.csv'} e {pasta / 'sem_acordo.csv'}")


if __name__ == "__main__":
    main()
