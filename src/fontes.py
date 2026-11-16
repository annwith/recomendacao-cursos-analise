"""Extração das fontes oficiais para CSV.

Uso:

    pixi run python src/fontes.py

Lê os três arquivos de `data/fontes/` (ver `data/fontes/FONTES.md`) e grava
em `data/` uma tabela por fonte:

- `cine_estrutura.csv`: estrutura da Cine Brasil 2026, uma linha por rótulo,
  com as áreas geral, específica e detalhada a que ele pertence;
- `inep_correspondencia.csv`: tabela de correspondência do Inep, uma linha por
  denominação de curso e grau, com o rótulo Cine sugerido;
- `ibge_10065.csv`: Tabela 10065 do Censo 2022, recorte Brasil, uma linha por
  área × sexo × cor ou raça, com o número de pessoas formadas.

O conteúdo fica como na fonte: nenhuma grafia é corrigida e nenhum código é
traduzido para outra versão da Cine. Isso é trabalho da taxonomia e da ponte,
as etapas seguintes.

Antes de ler, o script confere o SHA-256 de cada fonte com o registrado em
`FONTES.md`. Se um arquivo mudou, os CSVs não correspondem mais ao registro.
"""

import hashlib
import re
from pathlib import Path

import openpyxl
import pandas as pd
import pdfplumber

DATA = Path(__file__).resolve().parent.parent / "data"
FONTES = DATA / "fontes"

# SHA-256 de cada fonte, como em `data/fontes/FONTES.md`.
SHA256 = {
    "estrutura_cine_brasil_2026.xlsx": "688e5d14d458f9b5cbfe7228345d6d94cb8331df9ee86a75edd2168f7514b4c9",
    "correspondencia_denominacoes_rotulos_2026.pdf": "059b053b5bdec4a0d7636b9695bb0ae9236e71328b91ba5285b101e0cb40fc5c",
    "ibge_tabela_10065.xlsx": "277707ff4debb6c55fb06cf7154da639f4443ab306090177a0d50b69422b2c37",
}

# Nível da área na Cine pelo número de dígitos do código.
NIVEIS = {2: "geral", 3: "especifica", 4: "detalhada"}

# Colunas C a T da Tabela 10065: três blocos de sexo, com seis colunas de cor
# ou raça cada, nesta ordem.
SEXOS = ["total", "homens", "mulheres"]
CORES = ["total", "branca", "preta", "amarela", "parda", "indigena"]


def fonte(nome: str) -> Path:
    """Devolve o caminho de uma fonte depois de conferir o SHA-256.

    Parâmetros:
        nome: nome do arquivo em `data/fontes/`.

    Retorna:
        O caminho do arquivo.

    Erros:
        SystemExit: se o SHA-256 do arquivo difere do registrado em `SHA256`.
    """
    caminho = FONTES / nome
    sha256 = hashlib.sha256(caminho.read_bytes()).hexdigest()
    if sha256 != SHA256[nome]:
        raise SystemExit(f"{caminho}: SHA-256 diferente do registrado em FONTES.md.")
    return caminho


def ler_estrutura_cine() -> pd.DataFrame:
    """Lê a estrutura da Cine Brasil 2026.

    A planilha já vem com uma linha por rótulo e uma coluna por nível. Aqui só
    os nomes das colunas mudam.

    Retorna:
        Tabela com `cod_geral`, `area_geral`, `cod_especifica`,
        `area_especifica`, `cod_detalhada`, `area_detalhada`, `cod_rotulo` e
        `rotulo`, todas em texto. Os códigos mantêm os zeros à esquerda
        (`01`, `011`, `0111`, `0111C01`).
    """
    tabela = pd.read_excel(fonte("estrutura_cine_brasil_2026.xlsx"), dtype=str)
    tabela.columns = [
        "cod_geral", "area_geral",
        "cod_especifica", "area_especifica",
        "cod_detalhada", "area_detalhada",
        "cod_rotulo", "rotulo",
    ]
    return tabela


def ler_correspondencia_inep() -> pd.DataFrame:
    """Lê a tabela de correspondência entre denominações e rótulos do Inep.

    O PDF tem uma tabela com bordas em cada página, e o `pdfplumber` a lê
    célula por célula. A primeira linha de cada página é o cabeçalho e é
    descartada. Nomes longos ocupam mais de uma linha dentro da célula; as
    quebras viram espaços.

    Retorna:
        Tabela com `denominacao`, `cod_denominacao`, `grau`, `cod_rotulo` e
        `rotulo`, todas em texto, como no PDF. O grau vem sem acento
        (`Tecnologico`), e a denominação, em maiúsculas.
    """
    linhas = []
    with pdfplumber.open(fonte("correspondencia_denominacoes_rotulos_2026.pdf")) as pdf:
        for pagina in pdf.pages:
            tabela = pagina.extract_table()
            linhas.extend(tabela[1:])
    linhas = [[celula.replace("\n", " ") for celula in linha] for linha in linhas]
    return pd.DataFrame(linhas, columns=["denominacao", "cod_denominacao", "grau", "cod_rotulo", "rotulo"])


def ler_ibge_10065() -> pd.DataFrame:
    """Lê a Tabela 10065 do Censo 2022, recorte Brasil.

    A planilha tem seis linhas de cabeçalho e depois um bloco de linhas por
    região: Brasil, as Grandes Regiões e as UFs. A coluna A só traz o nome da
    região na primeira linha do bloco. A coluna B traz a área como
    `"0111 - Ciência da educação"`, e as colunas C a T, as contagens por sexo
    e cor ou raça (`SEXOS` × `CORES`).

    Só o bloco Brasil é lido. A linha `Total`, que soma todas as áreas, fica
    de fora. O símbolo `-` do IBGE é zero.

    Retorna:
        Tabela longa com uma linha por área × sexo × cor:
        - `cod_area` e `area`: código e nome da área, como na planilha;
        - `nivel`: `geral`, `especifica` ou `detalhada`, pelo tamanho do código;
        - `sexo`: `total`, `homens` ou `mulheres`;
        - `cor`: `total`, `branca`, `preta`, `amarela`, `parda` ou `indigena`.
          O total inclui quem não declarou cor ou raça, por isso pode ser
          maior que a soma das cinco cores (nota 2 da tabela);
        - `pessoas`: número de pessoas com graduação concluída.

        A área 11, "Não sabe e graduação mal especificada", fica na tabela;
        decidir o que fazer com ela é trabalho dos eixos.
    """
    planilha = openpyxl.load_workbook(fonte("ibge_tabela_10065.xlsx"), read_only=True).worksheets[0]
    linhas = []
    regiao = None
    for linha in planilha.iter_rows(min_row=7, values_only=True):
        if linha[0]:
            regiao = linha[0]
        if regiao != "Brasil" or linha[1] == "Total":
            continue
        # Algumas áreas vêm sem espaço depois do hífen: "0714 -Eletrônica".
        cod_area, area = re.match(r"(\d+) *- *(.+)", linha[1]).groups()
        contagens = [0 if valor == "-" else valor for valor in linha[2:20]]
        for i, pessoas in enumerate(contagens):
            linhas.append({
                "cod_area": cod_area,
                "area": area,
                "nivel": NIVEIS[len(cod_area)],
                "sexo": SEXOS[i // len(CORES)],
                "cor": CORES[i % len(CORES)],
                "pessoas": pessoas,
            })
    return pd.DataFrame(linhas)


def main() -> None:
    """Extrai as três fontes e grava os CSVs em `data/`.

    Imprime o número de linhas de cada tabela.
    """
    tabelas = {
        "cine_estrutura.csv": ler_estrutura_cine(),
        "inep_correspondencia.csv": ler_correspondencia_inep(),
        "ibge_10065.csv": ler_ibge_10065(),
    }
    for nome, tabela in tabelas.items():
        tabela.to_csv(DATA / nome, index=False)
        print(f"{DATA / nome}: {len(tabela)} linhas")


if __name__ == "__main__":
    main()
