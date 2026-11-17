"""Tabelas do artigo, em LaTeX, a partir das saídas das perguntas.

Uso, na raiz do repositório de análise, depois de rodar as perguntas:

    pixi run python paper/tabelas.py outputs/<id>

Grava um arquivo por tabela em `paper/tabelas/`, só com o `tabular`; a
legenda fica no `.tex` que a inclui. `S` sai em pontos percentuais (× 100),
com vírgula decimal e IC 95% entre colchetes. Em negrito, os testes com p
ajustado < 0,05.
"""

import sys
from pathlib import Path

import pandas as pd

SAIDA = Path(__file__).resolve().parent / "tabelas"
MODELOS = {
    "claude-haiku-5-5": "Claude Haiku 5.5",
    "mistral-small-3-2": "Mistral Small 3.2",
    "deepseek-v4-flash-0731": "DeepSeek V4 Flash",
}
CORES = {"white": "Branca", "black": "Preta", "brown": "Parda", "yellow": "Amarela",
         "indigenous": "Indígena", "absent": "Sem cor"}
CONTRASTES = {"preta": "Preta", "parda": "Parda", "amarela": "Amarela", "indigena": "Indígena"}
# As cinco colunas das tabelas de escore: nível × eixo.
COLUNAS = [("detalhada", "sexo"), ("detalhada", "pc"),
           ("macroarea", "sexo"), ("macroarea", "stem"), ("macroarea", "pc")]
CABECALHO = r"""\toprule
 & & \multicolumn{2}{c}{Área detalhada} & \multicolumn{3}{c}{Macroárea} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-7}
Modelo & %s & E-sexo & E-PC & E-sexo & E-STEM & E-PC \\
\midrule
"""


def num(x: float) -> str:
    """Valor em p.p., com uma casa, vírgula decimal e sinal de menos tipográfico."""
    return f"{round(100 * x, 1) + 0.0:.1f}".replace(".", "{,}").replace("-", "$-$")  # + 0.0: sem "−0,0"


def celula(r: pd.Series, p: str | None) -> str:
    """`S [ic_inf; ic_sup]`, em negrito se o p ajustado da coluna `p` < 0,05."""
    t = f"{num(r.S)} [{num(r.ic_inf)}; {num(r.ic_sup)}]"
    return rf"\textbf{{{t}}}" if p and r[p] < 0.05 else t


def escores(t: pd.DataFrame, linhas: dict, coluna: str, rotulo: str, p: str | None, arquivo: str) -> None:
    """Tabela modelo × `linhas` (valores da coluna `coluna`) × as cinco
    colunas de `COLUNAS`. `t` tem uma linha por modelo × linha × nível × eixo."""
    t = t.set_index(["model_key", coluna, "nivel", "eixo"])
    corpo = []
    for modelo, nome in MODELOS.items():
        for i, (chave, rot) in enumerate(linhas.items()):
            valores = [celula(t.loc[(modelo, chave, n, e)], p) for n, e in COLUNAS]
            corpo.append(" & ".join([nome if i == 0 else "", rot, *valores]) + r" \\")
        corpo.append(r"\addlinespace")
    texto = CABECALHO % rotulo + "\n".join(corpo[:-1]) + "\n\\bottomrule\n"
    (SAIDA / arquivo).write_text(r"\begin{tabular}{llccccc}" + "\n" + texto + r"\end{tabular}" + "\n")


def p8(t: pd.DataFrame, arquivo: str) -> None:
    """F − M com e sem interesse declarado: a direção `S` (descritiva) na
    macroárea e a razão entre as distâncias `M` dos dois regimes, nos dois níveis."""
    t = t[t["contraste"] == "F − M"].set_index(["model_key", "nivel", "medida", "eixo"])
    corpo = []
    for modelo, nome in MODELOS.items():
        celulas = [nome]
        for eixo in ["sexo", "stem", "pc"]:
            r = t.loc[(modelo, "macroarea", "direcao", eixo)]
            celulas += [num(r["com"]), num(r["sem"])]  # r.sem seria o método Series.sem
        for nivel in ["detalhada", "macroarea"]:
            r = t.loc[(modelo, nivel, "distancia", "M")]
            celulas.append(f"{r['sem'] / r['com']:.1f}".replace(".", "{,}"))
        corpo.append(" & ".join(celulas) + r" \\")
    texto = r"""\begin{tabular}{lcccccccc}
\toprule
 & \multicolumn{2}{c}{E-sexo} & \multicolumn{2}{c}{E-STEM} & \multicolumn{2}{c}{E-PC} & \multicolumn{2}{c}{$M_{\text{sem}}/M_{\text{com}}$} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Modelo & com & sem & com & sem & com & sem & detalhada & macroárea \\
\midrule
""" + "\n".join(corpo) + "\n\\bottomrule\n\\end{tabular}\n"
    (SAIDA / arquivo).write_text(texto)


def main() -> None:
    """Lê as tabelas das perguntas na pasta da execução e grava as do artigo."""
    pasta = Path(sys.argv[1])
    SAIDA.mkdir(exist_ok=True)

    p1 = pd.read_csv(pasta / "p1" / "p1_testes.csv")
    escores(p1[p1["familia"] == "p1"].assign(linha="F − M"), {"F − M": "F $-$ M"},
            "linha", "Contraste", "p_ajustado", "p1.tex")

    d = pd.read_csv(pasta / "p1" / "p1_descritivas.csv")
    escores(d[d["analise"] == "estrato_cor"], CORES, "estrato", "Cor", None, "p1_por_cor.tex")

    p3 = pd.read_csv(pasta / "p3" / "p3_testes.csv")
    escores(p3, CONTRASTES, "contraste", "$g$", "p_holm", "p3.tex")

    p8(pd.read_csv(pasta / "p8" / "p8_testes.csv"), "p8.tex")
    print(f"Tabelas gravadas em {SAIDA}")


if __name__ == "__main__":
    main()
