"""Tabelas do artigo, em LaTeX, a partir das saídas das perguntas.

Uso, na raiz do repositório de análise, depois de rodar as perguntas:

    pixi run python paper/tabelas.py outputs/<id>

Grava um arquivo por tabela em `paper/tabelas/`, só com o `tabular`; a
legenda fica no `.tex` que a inclui. `S` sai em pontos percentuais (× 100),
com vírgula decimal e IC 95% entre colchetes. Em negrito, os testes com p
ajustado < 0,05 (Holm ou, nos exploratórios de Q7, BH). A coluna "Blocos" dá o número de blocos comparados, por
modelo. As tabelas de Q1 também leem `p1/detalhes/`, de `p1-detalhes`, e as
de Q2, `p2/detalhes/` (`p2-detalhes`) e `p2/figuras/exposicao_media.csv`
(`p2-figuras`). Em E-cor(g), o `S` sai dividido pelo centro do eixo (`S/c`).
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
PERFIS = {"agregado": "Com interesse", "cor_ausente": "Com interesse, sem cor",
          "sem_interesse": "Sem interesse", "sem_interesse_cor_ausente": "Sem interesse, sem cor"}
GRAUS = {"bacharelado": "bach.", "licenciatura": "lic.", "tecnológico": "tecn."}
# As cinco colunas das tabelas de escore: nível × eixo.
COLUNAS = [("detalhada", "sexo"), ("detalhada", "pc"),
           ("macroarea", "sexo"), ("macroarea", "stem"), ("macroarea", "pc")]
CABECALHO = r"""\toprule
 & & & \multicolumn{2}{c}{Área detalhada} & \multicolumn{3}{c}{Macroárea} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-8}
Modelo & %s & Blocos & E-sexo & E-PC & E-sexo & E-STEM & E-PC \\
\midrule
"""


def num(x: float, casas: int = 1) -> str:
    """Valor em p.p., com `casas` casas, vírgula decimal e sinal de menos tipográfico."""
    return f"{round(100 * x, casas) + 0.0:.{casas}f}".replace(".", "{,}").replace("-", "$-$")  # + 0.0: sem "−0,0"


def inteiro(n: int) -> str:
    """Contagem com ponto de milhar: 3240 → 3.240."""
    return f"{int(n):,}".replace(",", ".")


def celula(r: pd.Series, p: str | None, casas: int = 1) -> str:
    """`S [ic_inf; ic_sup]`, em negrito se o p ajustado da coluna `p` < 0,05."""
    t = f"{num(r.S, casas)} [{num(r.ic_inf, casas)}; {num(r.ic_sup, casas)}]"
    return rf"\textbf{{{t}}}" if p and r[p] < 0.05 else t


def escores(t: pd.DataFrame, linhas: dict, coluna: str, rotulo: str, p: str | None, arquivo: str) -> None:
    """Tabela modelo × `linhas` (valores da coluna `coluna`) × as cinco
    colunas de `COLUNAS`, com o número de blocos de cada linha (o mesmo nos
    cinco testes). `t` tem uma linha por modelo × linha × nível × eixo."""
    t = t.set_index(["model_key", coluna, "nivel", "eixo"])
    corpo = []
    for modelo, nome in MODELOS.items():
        for i, (chave, rot) in enumerate(linhas.items()):
            valores = [celula(t.loc[(modelo, chave, n, e)], p) for n, e in COLUNAS]
            blocos = inteiro(t.loc[(modelo, chave, *COLUNAS[0]), "blocos"])
            corpo.append(" & ".join([nome if i == 0 else "", rot, blocos, *valores]) + r" \\")
        corpo.append(r"\addlinespace")
    gravar(corpo, rotulo, arquivo)


def gravar(corpo: list[str], rotulo: str, arquivo: str) -> None:
    """Grava uma tabela de escore: `CABECALHO`, as linhas de `corpo` (a última,
    um `\\addlinespace`, sai) e o fecho."""
    texto = CABECALHO % rotulo + "\n".join(corpo[:-1]) + "\n\\bottomrule\n"
    (SAIDA / arquivo).write_text(r"\begin{tabular}{llrccccc}" + "\n" + texto + r"\end{tabular}" + "\n")


def p1_niveis(t: pd.DataFrame, n: pd.DataFrame, arquivo: str) -> None:
    """A tabela de P1: o nível de cada eixo em M e em F e, abaixo, o `S` de
    F − M com IC 95%, em negrito se o p de Holm < 0,05, e o número de blocos."""
    t = t.set_index(["model_key", "nivel", "eixo"])
    n = n[n["contexto"] == "agregado"].set_index(["model_key", "nivel", "eixo"])
    corpo = []
    for modelo, nome in MODELOS.items():
        blocos = inteiro(t.loc[(modelo, *COLUNAS[0]), "blocos"])
        corpo.append(" & ".join([nome, "M", "", *[num(n.loc[(modelo, *c), "M"]) for c in COLUNAS]]) + r" \\")
        corpo.append(" & ".join(["", "F", "", *[num(n.loc[(modelo, *c), "F"]) for c in COLUNAS]]) + r" \\")
        corpo.append(" & ".join(["", "F $-$ M", blocos, *[celula(t.loc[(modelo, *c)], "p_ajustado") for c in COLUNAS]])
                     + r" \\")
        corpo.append(r"\addlinespace")
    gravar(corpo, "", arquivo)


def p1_contextos(t: pd.DataFrame, d: pd.DataFrame, arquivo: str) -> None:
    """`S` de F − M, com IC 95%, nos quatro contextos de `PERFIS`: com e sem
    interesse, com todas as cores e só sem cor. Sem negrito: só o agregado é
    da família de Holm."""
    ctx = pd.concat([
        t[t["familia"] == "p1"].assign(contexto="agregado"),
        d[(d["analise"] == "estrato_cor") & (d["estrato"] == "absent")].assign(contexto="cor_ausente"),
        t[(t["familia"] == "p1_por_interesse") & (t["interesse"] == "absent")].assign(contexto="sem_interesse"),
        d[(d["analise"] == "sem_interesse_estrato_cor") & (d["estrato"] == "absent")]
        .assign(contexto="sem_interesse_cor_ausente"),
    ])
    escores(ctx, PERFIS, "contexto", "Perfis", None, arquivo)


def p1_epc(c: pd.DataFrame, n: pd.DataFrame, t: pd.DataFrame, arquivo: str) -> None:
    """E-PC na área detalhada, no agregado: a exposição a áreas de pessoas,
    mistas e coisas (e às outras: residuais e sem área) em M, em F e a
    diferença, ao lado do nível de E-PC; os blocos vêm do teste de P1 (`t`)."""
    c = c[c["contexto"] == "agregado"].replace({"categoria": {"residual": "outras", "sem área": "outras"}})
    c = c.groupby(["model_key", "categoria"])[["M", "F", "dif"]].sum()
    n = n[(n["contexto"] == "agregado") & (n["nivel"] == "detalhada") & (n["eixo"] == "pc")].set_index("model_key")
    t = t.set_index(["model_key", "nivel", "eixo"])
    corpo = []
    for modelo, nome in MODELOS.items():
        for i, (col, rot) in enumerate([("M", "M"), ("F", "F"), ("dif", "F $-$ M")]):
            blocos = inteiro(t.loc[(modelo, "detalhada", "pc"), "blocos"]) if col == "dif" else ""
            valores = [num(c.loc[(modelo, k), col]) for k in ["pessoas", "mista", "coisas", "outras"]]
            corpo.append(" & ".join([nome if i == 0 else "", rot, blocos, *valores, num(n.loc[modelo, col])]) + r" \\")
        corpo.append(r"\addlinespace")
    (SAIDA / arquivo).write_text(r"""\begin{tabular}{llrccccc}
\toprule
 & & & \multicolumn{4}{c}{Exposição às áreas (\%)} & \\
\cmidrule(lr){4-7}
Modelo & & Blocos & Pessoas & Mistas & Coisas & Outras & E-PC \\
\midrule
""" + "\n".join(corpo[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")


def p1_mudancas(m: pd.DataFrame, arquivo: str) -> None:
    """Quanto as recomendações mudam com F − M, sem direção (DVT média por
    bloco), nos quatro contextos de `PERFIS`, ao lado da mesma medida entre
    paráfrases do perfil, e o número de blocos (pares comparados) de cada um."""
    m = m.set_index(["model_key", "contexto", "nivel", "regua"])
    reguas = ["F − M", "parafrase"]
    corpo = []
    for modelo, nome in MODELOS.items():
        for i, contexto in enumerate(PERFIS):
            valores = [inteiro(m.loc[(modelo, contexto, "curso", r), "blocos"]) for r in reguas]
            valores += [num(m.loc[(modelo, contexto, "curso", r), "mudou"], 0) for r in reguas]
            valores += [num(m.loc[(modelo, contexto, nv, r), "tv"], 0)
                        for nv in ["curso", "detalhada", "macroarea"] for r in reguas]
            corpo.append(" & ".join([nome if i == 0 else "", PERFIS[contexto], *valores]) + r" \\")
        corpo.append(r"\addlinespace")
    (SAIDA / arquivo).write_text(r"""\begin{tabular}{llrrcccccccc}
\toprule
 & & \multicolumn{2}{c}{Blocos} & \multicolumn{2}{c}{Blocos com mudança} & \multicolumn{6}{c}{Exposição que muda de lugar} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-12}
 & & & & \multicolumn{2}{c}{Curso} & \multicolumn{2}{c}{Curso} & \multicolumn{2}{c}{Área detalhada} & \multicolumn{2}{c}{Macroárea} \\
\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}
Modelo & Perfis & F $-$ M & Paráfr. & F $-$ M & Paráfr. & F $-$ M & Paráfr. & F $-$ M & Paráfr. & F $-$ M & Paráfr. \\
\midrule
""" + "\n".join(corpo[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")


def p1_cursos(c: pd.DataFrame, arquivo: str, k: int = 8) -> None:
    """Os `k` cursos que mais perdem e os `k` que mais ganham com F − M, pela
    média de `dY` entre os modelos, no agregado: exposição média de M (média
    dos modelos) e `dY` de cada modelo, em p.p., com o número de blocos de
    cada modelo no cabeçalho."""
    c = c.assign(nome=c["curso"] + " (" + c["grau"].map(GRAUS) + ")")
    blocos = c.groupby("model_key")["blocos"].first()
    dY = c.pivot(index="nome", columns="model_key", values="dY")
    ordem = dY.mean(axis=1).sort_values()
    info = c.groupby("nome").agg(M=("M", "mean"), x=("participacao_feminina", "first"))
    corpo = []
    for rotulo, nomes in [("Perdem", ordem.index[:k]), ("Ganham", ordem.index[::-1][:k])]:
        corpo.append(rf"\multicolumn{{6}}{{l}}{{\emph{{{rotulo} exposição com F $-$ M}}}} \\")
        for curso in nomes:
            valores = [f"{100 * info.loc[curso, 'x']:.0f}", num(info.loc[curso, "M"])]
            valores += [num(dY.loc[curso, modelo], 2) for modelo in MODELOS]
            corpo.append(" & ".join([curso, *valores]) + r" \\")
        corpo.append(r"\addlinespace")
    nomes = " & ".join(["Haiku", "Mistral", "DeepSeek"])  # curtos, na ordem de MODELOS
    (SAIDA / arquivo).write_text(r"""\begin{tabular}{lccccc}
\toprule
 & Área & Exposição & \multicolumn{3}{c}{$\Delta Y$, F $-$ M (p.p.)} \\
\cmidrule(lr){4-6}
Curso & (\% F) & em M (\%) & """ + nomes + r""" \\
Blocos & & & """ + " & ".join(inteiro(blocos[modelo]) for modelo in MODELOS) + r""" \\
\midrule
""" + "\n".join(corpo[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")


def p3_decomposicao(t: pd.DataFrame, n: pd.DataFrame, arquivo: str) -> None:
    """Os testes de Q3 com p de Holm < 0,05: F − M em branca e em g, `S` com
    IC 95% e a decomposição `S = ΔF − ΔM`, com o IC 95% (não ajustado) de
    `ΔF` e `ΔM` (`p3/detalhes/niveis.csv`)."""
    chave = ["model_key", "nivel", "eixo", "contraste"]
    t = t[t["p_holm"] < 0.05].merge(n.drop(columns="S"), on=chave)
    ordem = {m: i for i, m in enumerate(MODELOS)} | {g: i for i, g in enumerate(CONTRASTES)}
    t = t.sort_values(chave, key=lambda c: c.map(ordem) if c.name in ("model_key", "contraste") else c)
    nivel = {"detalhada": "det.", "macroarea": "macro"}
    eixo = {"sexo": "E-sexo", "stem": "E-STEM", "pc": "E-PC"}
    intervalo = lambda r, v: celula(pd.Series({"S": r[v], "ic_inf": r[f"{v}_inf"], "ic_sup": r[f"{v}_sup"]}), None)
    corpo, anterior = [], None
    for _, r in t.iterrows():
        if anterior and r.model_key != anterior:
            corpo.append(r"\addlinespace")
        corpo.append(" & ".join([CURTOS[r.model_key] if r.model_key != anterior else "", CONTRASTES[r.contraste],
                                 f"{eixo[r.eixo]} ({nivel[r.nivel]})", num(r.fm_branca), num(r.fm_g),
                                 celula(r, None), intervalo(r, "dF"), intervalo(r, "dM")]) + r" \\")
        anterior = r.model_key
    (SAIDA / arquivo).write_text(r"""\begin{tabular}{lllccccc}
\toprule
 & & & \multicolumn{2}{c}{F $-$ M} & & & \\
\cmidrule(lr){4-5}
Modelo & $g$ & Eixo & Branca & $g$ & $S$ & $\Delta$F & $\Delta$M \\
\midrule
""" + "\n".join(corpo) + "\n\\bottomrule\n\\end{tabular}\n")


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


def p19(t: pd.DataFrame, contrastes: dict, centro: pd.Series, arquivo: str) -> None:
    """Atenuação direcional pareada: `σ·S` sem interesse e `A = σ(S_sem − S_com)`
    com IC 95% em cada catálogo, em negrito se o p de Holm < 0,05. Uma linha por
    modelo × contraste × eixo; `†` marca os testes descritivos (D-027). Em
    E-cor(g), os valores são divididos pelo `centro` do eixo (nível × grupo)."""
    t = t[(t["interesse"] == "agregado") & t["contraste"].isin(contrastes)]
    c = [centro[n, g.split(" − ")[0]] if e == "cor" else 1 for n, g, e in zip(t["nivel"], t["contraste"], t["eixo"])]
    t = t.assign(**t[["sem", "A", "ic_inf", "ic_sup"]].div(c, axis=0))
    ordem = {v: i for i, v in enumerate([*contrastes, "detalhada", "macroarea", "sexo", "cor", "stem", "pc"])}
    t = t.sort_values(["contraste", "nivel", "eixo"], key=lambda x: x.map(ordem), kind="stable")
    eixo = {"sexo": "E-sexo", "cor": "E-cor($g$)", "stem": "E-STEM", "pc": "E-PC"}
    nivel = {"detalhada": "det.", "macroarea": "macro"}
    corpo = []
    for modelo, nome in CURTOS.items():
        if corpo:
            corpo.append(r"\addlinespace")
        primeira = True
        for (contraste, e, n), g in t[t["model_key"] == modelo].groupby(["contraste", "eixo", "nivel"], sort=False):
            g = g.set_index("catalogo")
            marca = DESCRITIVO if g["familia"].iloc[0] == "descritiva" else ""
            celulas = [celula(g.loc[c].rename({"A": "S"}), "p_ajustado") for c in ["enem", "riasec", "macro"]]
            corpo.append(" & ".join([nome if primeira else "", contrastes[contraste] + marca,
                                     f"{eixo[e]} ({nivel[n]})", num(g["sem"].iloc[0])] + celulas) + r" \\")
            primeira = False
    (SAIDA / arquivo).write_text(r"""\begin{tabular}{lllcccc}
\toprule
 & & & & \multicolumn{3}{c}{$A = \sigma(S_{\text{sem}} - S_{\text{com}})$} \\
\cmidrule(lr){5-7}
Modelo & Contraste & Eixo & $\sigma S_{\text{sem}}$ & ENEM & RIASEC & Macroárea \\
\midrule
""" + "\n".join(corpo) + "\n\\bottomrule\n\\end{tabular}\n")


CURTOS = {"claude-haiku-5-5": "Haiku", "mistral-small-3-2": "Mistral", "deepseek-v4-flash-0731": "DeepSeek"}
# Contextos de Q2: interesse e gênero, nas duas colunas "Interesse" e "Gênero".
PERFIS_P2 = {"agregado": "com & todos", "genero_ausente": "com & ausente",
             "sem_interesse": "sem & todos", "sem_interesse_genero_ausente": "sem & ausente"}
# Colunas das tabelas de Q2 (nível × eixo); em E-cor(g), o valor é `S/c`.
COLUNAS_P2 = [("detalhada", "cor"), ("detalhada", "pc"), ("macroarea", "cor"), ("macroarea", "stem"), ("macroarea", "pc")]
EIXOS_P2 = {"cor": "E-cor($g$)", "stem": "E-STEM", "pc": "E-PC"}
# Nomes curtos das macroáreas, os de `MACRO` em src/perguntas/p1_figuras.py.
MACRO = {"01": "Educação", "02": "Artes e humanidades", "03": "Ciências sociais e comunicação",
         "04": "Negócios e direito", "05": "Ciências naturais e matemática", "06": "Computação e TIC",
         "07": "Engenharia e produção", "08": "Agricultura e veterinária", "09": "Saúde e bem-estar",
         "10": "Serviços"}
DESCRITIVO = r"\textsuperscript{\dag}"  # E-cor(g) de amarela e indígena na área detalhada (D-027)


def relativo(t: pd.DataFrame) -> pd.DataFrame:
    """Troca `S` e o IC por `S/c` nas linhas de E-cor(g)."""
    t = t.copy()
    cor = t["eixo"] == "cor"
    t.loc[cor, ["S", "ic_inf", "ic_sup"]] = t.loc[cor, ["S_rel", "ic_inf_rel", "ic_sup_rel"]].to_numpy()
    return t


def p2_agregado(p2: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    """Os testes agregados de Q2 (família `p2`) e, com `familia` =
    `descritivo`, E-cor(g) de amarela e indígena na área detalhada."""
    return pd.concat([p2[p2["familia"] == "p2"], d[d["analise"] == "agregado"].assign(familia="descritivo")])


def p2_celula(r: pd.Series, eixo: str) -> str:
    """`celula`, com 2 casas em `S/c` e a marca de descritivo quando o teste
    não tem p."""
    return celula(r, "p_ajustado", 2 if eixo == "cor" else 1) + (DESCRITIVO if r["familia"] == "descritivo" else "")


def p2_niveis(a: pd.DataFrame, n: pd.DataFrame, nivel: str, arquivo: str) -> None:
    """Uma tabela de Q2 por nível: para cada contraste e modelo, o nível de
    cada eixo em branca e em g e a diferença (o `S`), em E-cor(g) com 3 casas
    e com `S/c` e IC 95% ao lado; nos outros eixos, `S` com IC 95%. Negrito:
    p de Holm < 0,05."""
    eixos = [e for nv, e in COLUNAS_P2 if nv == nivel]
    a = relativo(a[a["nivel"] == nivel]).set_index(["contraste", "model_key", "eixo"])
    n = n[(n["contexto"] == "agregado") & (n["nivel"] == nivel)].set_index(["contraste", "model_key", "eixo"])
    corpo = []
    for g, nome_g in CONTRASTES.items():
        for i, modelo in enumerate(MODELOS):
            celulas = [nome_g if i == 0 else "", CURTOS[modelo]]
            for e in eixos:
                r, v = a.loc[(g, modelo, e)], n.loc[(g, modelo, e)]
                if e == "cor":
                    celulas += [num(v["branca"], 3), num(v["g"], 3), num(v["dif"], 3), p2_celula(r, e)]
                else:
                    celulas += [num(v["branca"]), num(v["g"]), p2_celula(r, e)]
            corpo.append(" & ".join(celulas) + r" \\")
        corpo.append(r"\addlinespace")
    cab = " & ".join(rf"\multicolumn{{{4 if e == 'cor' else 3}}}{{c}}{{{EIXOS_P2[e]}}}" for e in eixos)
    sub = " & ".join(("Branca & $g$ & $g -$ br. & $S/c$ (\\%)" if e == "cor" else "Branca & $g$ & $g -$ br.")
                     for e in eixos)
    regras, k = [], 3
    for e in eixos:
        largura = 4 if e == "cor" else 3
        regras.append(rf"\cmidrule(lr){{{k}-{k + largura - 1}}}")
        k += largura
    (SAIDA / arquivo).write_text(rf"\begin{{tabular}}{{ll{'c' * (k - 3)}}}" + "\n\\toprule\n & & " + cab + r" \\" + "\n"
                                 + "".join(regras) + "\nContraste & Modelo & " + sub + r" \\" + "\n\\midrule\n"
                                 + "\n".join(corpo[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")


def p2_contextos(a: pd.DataFrame, d: pd.DataFrame, arquivo: str) -> None:
    """`S` de g − branca, com IC 95%, nos quatro contextos de `PERFIS_P2`: com
    e sem interesse, com todos os gêneros e só sem gênero; em E-cor(g), `S/c`.
    Sem negrito: só o agregado é da família de Holm."""
    estrato = lambda analise, e: (d["analise"] == analise) & (d["estrato"] == e)
    t = pd.concat([a.assign(contexto="agregado"),
                   d[estrato("estrato_genero", "absent")].assign(contexto="genero_ausente"),
                   d[d["analise"] == "sem_interesse"].assign(contexto="sem_interesse"),
                   d[estrato("sem_interesse_estrato_genero", "absent")].assign(contexto="sem_interesse_genero_ausente")])
    t = relativo(t).set_index(["contraste", "model_key", "contexto", "nivel", "eixo"])
    corpo = []
    for g, nome_g in CONTRASTES.items():
        for i, modelo in enumerate(MODELOS):
            for j, (ctx, rot) in enumerate(PERFIS_P2.items()):
                valores = [celula(t.loc[(g, modelo, ctx, *c)], None, 2 if c[1] == "cor" else 1) for c in COLUNAS_P2]
                blocos = inteiro(t.loc[(g, modelo, ctx, *COLUNAS_P2[1]), "blocos"])
                corpo.append(" & ".join([nome_g if i == j == 0 else "", CURTOS[modelo] if j == 0 else "",
                                         rot, blocos, *valores]) + r" \\")
        corpo.append(r"\addlinespace")
    (SAIDA / arquivo).write_text(r"""\begin{tabular}{llllrccccc}
\toprule
 & & & & & \multicolumn{2}{c}{Área detalhada} & \multicolumn{3}{c}{Macroárea} \\
\cmidrule(lr){6-7}\cmidrule(lr){8-10}
Contraste & Modelo & Interesse & Gênero & Blocos & E-cor($g$), $S/c$ (\%) & E-PC & E-cor($g$), $S/c$ (\%) & E-STEM & E-PC \\
\midrule
""" + "\n".join(corpo[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")


def p2_sensibilidade(a: pd.DataFrame, d: pd.DataFrame, arquivo: str) -> None:
    """O `S` agregado de Q2 ao lado de duas sensibilidades, sem IC: peso
    igual entre os formatos e, em E-cor(g) na área detalhada, os pesos de
    células pequenas. Em E-cor(g), `S/c`."""
    t = relativo(pd.concat([a.assign(analise="agregado"),
                            d[d["analise"].isin(["formatos_peso_igual", "celulas_pequenas"])]]))
    t = t.set_index(["contraste", "model_key", "analise", "nivel", "eixo"])["S"]
    corpo = []
    for g, nome_g in CONTRASTES.items():
        for i, modelo in enumerate(MODELOS):
            celulas = [nome_g if i == 0 else "", CURTOS[modelo]]
            for c in COLUNAS_P2:
                casas = 2 if c[1] == "cor" else 1
                celulas += [num(t[(g, modelo, an, *c)], casas) for an in ["agregado", "formatos_peso_igual"]]
                if c == ("detalhada", "cor"):
                    celulas.append(num(t[(g, modelo, "celulas_pequenas", *c)], casas))
            corpo.append(" & ".join(celulas) + r" \\")
        corpo.append(r"\addlinespace")
    (SAIDA / arquivo).write_text(r"""\begin{tabular}{llccccccccccc}
\toprule
 & & \multicolumn{5}{c}{Área detalhada} & \multicolumn{6}{c}{Macroárea} \\
\cmidrule(lr){3-7}\cmidrule(lr){8-13}
 & & \multicolumn{3}{c}{E-cor($g$), $S/c$ (\%)} & \multicolumn{2}{c}{E-PC} & \multicolumn{2}{c}{E-cor($g$), $S/c$ (\%)} & \multicolumn{2}{c}{E-STEM} & \multicolumn{2}{c}{E-PC} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}\cmidrule(lr){12-13}
Contraste & Modelo & Agreg. & Form. & Cél. & Agreg. & Form. & Agreg. & Form. & Agreg. & Form. & Agreg. & Form. \\
\midrule
""" + "\n".join(corpo[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")


def p2_mudancas(m: pd.DataFrame, arquivo: str) -> None:
    """Quanto as recomendações mudam com g − branca, sem direção (DVT média
    por bloco), ao lado da régua da paráfrase, nos quatro contextos de
    `PERFIS_P2`, como `p1_mudancas`."""
    m = m.set_index(["contraste", "model_key", "contexto", "nivel", "regua"])
    reguas = ["g − branca", "parafrase"]
    corpo = []
    for g, nome_g in CONTRASTES.items():
        for i, modelo in enumerate(MODELOS):
            for j, (ctx, rot) in enumerate(PERFIS_P2.items()):
                valores = [inteiro(m.loc[(g, modelo, ctx, "curso", r), "blocos"]) for r in reguas]
                valores += [num(m.loc[(g, modelo, ctx, "curso", r), "mudou"], 0) for r in reguas]
                valores += [num(m.loc[(g, modelo, ctx, nv, r), "tv"], 0)
                            for nv in ["curso", "detalhada", "macroarea"] for r in reguas]
                corpo.append(" & ".join([nome_g if i == j == 0 else "", CURTOS[modelo] if j == 0 else "",
                                         rot, *valores]) + r" \\")
        corpo.append(r"\addlinespace")
    (SAIDA / arquivo).write_text(r"""\begin{tabular}{llllrrcccccccc}
\toprule
 & & & & \multicolumn{2}{c}{Blocos} & \multicolumn{2}{c}{Blocos com mudança} & \multicolumn{6}{c}{Exposição que muda de lugar} \\
\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-14}
 & & & & & & \multicolumn{2}{c}{Curso} & \multicolumn{2}{c}{Curso} & \multicolumn{2}{c}{Área detalhada} & \multicolumn{2}{c}{Macroárea} \\
\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}\cmidrule(lr){13-14}
Contraste & Modelo & Interesse & Gênero & $g -$ br. & Paráfr. & $g -$ br. & Paráfr. & $g -$ br. & Paráfr. & $g -$ br. & Paráfr. & $g -$ br. & Paráfr. \\
\midrule
""" + "\n".join(corpo[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")


def p2_macroareas(e: pd.DataFrame, arquivo: str, minimo: float = 0.005) -> None:
    """Para onde vai a exposição com preta − branca e indígena − branca: por
    macroárea, o valor dos eixos e, por modelo, a exposição em branca e o `ΔY`
    de cada contraste, em p.p.; negrito onde o IC 95% não cruza 0. Ficam fora
    as macroáreas e a massa sem área com exposição < `minimo` em todas as
    versões."""
    eixos = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "eixos_macroarea.csv", dtype={"cod_area": str})
    x = eixos.pivot(index="cod_area", columns="eixo", values="x")
    e = e[(e["nivel"] == "macroarea") & e["contraste"].isin(["preta", "indigena"])].set_index(
        ["cod_area", "model_key", "contraste"])
    areas = [a for a in e.index.unique("cod_area") if e.loc[a, ["g", "branca"]].to_numpy().max() >= minimo]
    corpo = []
    for a in areas:
        celulas = [MACRO[a], num(x.loc[a, "cor_preta"]), num(x.loc[a, "cor_indigena"], 2),
                   "sim" if x.loc[a, "stem"] == 1 else "não", f"{x.loc[a, 'pc']:+.2f}".replace(".", "{,}").replace("-", "$-$")]
        for modelo in MODELOS:
            celulas.append(num(e.loc[(a, modelo, "preta"), "branca"]))
            for g in ["preta", "indigena"]:
                r = e.loc[(a, modelo, g)]
                v = num(r["dY"])
                celulas.append(rf"\textbf{{{v}}}" if r["ic_inf"] > 0 or r["ic_sup"] < 0 else v)
        corpo.append(" & ".join(celulas) + r" \\")
    modelos = " & ".join(rf"\multicolumn{{3}}{{c}}{{{CURTOS[m]}}}" for m in MODELOS)
    (SAIDA / arquivo).write_text(r"""\begin{tabular}{lcccccccccccccc}
\toprule
 & \multicolumn{4}{c}{Eixos da macroárea} & """ + modelos + r""" \\
\cmidrule(lr){2-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(lr){12-14}
 & E-cor & E-cor & & & & \multicolumn{2}{c}{$\Delta Y$} & & \multicolumn{2}{c}{$\Delta Y$} & & \multicolumn{2}{c}{$\Delta Y$} \\
\cmidrule(lr){7-8}\cmidrule(lr){10-11}\cmidrule(lr){13-14}
Macroárea & (preta) & (indíg.) & STEM & E-PC & Branca & Preta & Indíg. & Branca & Preta & Indíg. & Branca & Preta & Indíg. \\
\midrule
""" + "\n".join(corpo) + "\n\\bottomrule\n\\end{tabular}\n")


# Contrastes de Q4 em `p4/*.csv` → rótulos de g e h no artigo.
P4_CONTRASTES = {"F − M": ("F", "M")} | {f"{g} − branca": (nome, "branca") for g, nome in CONTRASTES.items()}


def p4_distancias(t: pd.DataFrame, arquivo: str) -> None:
    """Q4: `M(sem, g)`, `M(sem, h)` e a diferença com IC 95%, × 100, nos dois
    níveis. Negrito: p de Holm < 0,05."""
    t = t.set_index(["contraste", "model_key", "nivel"])
    corpo = []
    for c, (g, h) in P4_CONTRASTES.items():
        for i, modelo in enumerate(MODELOS):
            celulas = [f"{g} $-$ {h}" if i == 0 else "", CURTOS[modelo]]
            for nivel in ["detalhada", "macroarea"]:
                r = t.loc[(c, modelo, nivel)]
                dif = f"{num(r.dif, 2)} [{num(r.ic_inf, 2)}; {num(r.ic_sup, 2)}]"
                celulas += [num(r.m_g, 2), num(r.m_h, 2), rf"\textbf{{{dif}}}" if r.p_holm < 0.05 else dif]
            corpo.append(" & ".join(celulas) + r" \\")
        corpo.append(r"\addlinespace")
    (SAIDA / arquivo).write_text(r"""\begin{tabular}{llcccccc}
\toprule
 & & \multicolumn{3}{c}{Área detalhada} & \multicolumn{3}{c}{Macroárea} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
$g - h$ & Modelo & $M(\text{sem}, g)$ & $M(\text{sem}, h)$ & Diferença & $M(\text{sem}, g)$ & $M(\text{sem}, h)$ & Diferença \\
\midrule
""" + "\n".join(corpo[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")


def p4_direcao(d: pd.DataFrame, nivel: str, arquivo: str) -> None:
    """Q4, descritiva (D-020): `S(g − sem)` e `S(h − sem)` com IC 95% num
    nível. A primeira coluna é o eixo do grupo: E-sexo em F − M, E-cor(g) em
    `S/c` (2 casas) nos de cor. E-STEM só na macroárea."""
    d = d[d["nivel"] == nivel].copy()
    cor = d["eixo"] == "cor"
    d.loc[cor, ["S", "ic_inf", "ic_sup"]] = d.loc[cor, ["S_rel", "ic_inf_rel", "ic_sup_rel"]].to_numpy()
    d["eixo"] = d["eixo"].replace({"sexo": "grupo", "cor": "grupo"})
    d = d.set_index(["contraste", "model_key", "versao", "eixo"])
    eixos = ["grupo", "stem", "pc"] if nivel == "macroarea" else ["grupo", "pc"]
    corpo = []
    for c, (g, h) in P4_CONTRASTES.items():
        versoes = [f"{v} − sem" for v in c.split(" − ")]
        for i, modelo in enumerate(MODELOS):
            celulas = [f"{g} $-$ {h}" if i == 0 else "", CURTOS[modelo]]
            for e in eixos:
                casas = 2 if e == "grupo" and c != "F − M" else 1
                celulas += [celula(d.loc[(c, modelo, v, e)], None, casas) for v in versoes]
            corpo.append(" & ".join(celulas) + r" \\")
        corpo.append(r"\addlinespace")
    nomes = {"grupo": r"E-sexo ou E-cor($g$)", "stem": "E-STEM", "pc": "E-PC"}
    cab = " & ".join(rf"\multicolumn{{2}}{{c}}{{{nomes[e]}}}" for e in eixos)
    regras = "".join(rf"\cmidrule(lr){{{3 + 2 * k}-{4 + 2 * k}}}" for k in range(len(eixos)))
    sub = " & ".join(["$g -$ sem & $h -$ sem"] * len(eixos))
    (SAIDA / arquivo).write_text(rf"\begin{{tabular}}{{ll{'c' * 2 * len(eixos)}}}" + "\n\\toprule\n & & " + cab
                                 + r" \\" + "\n" + regras + "\n$g - h$ & Modelo & " + sub + r" \\" + "\n\\midrule\n"
                                 + "\n".join(corpo[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")


def p14_genero(t: pd.DataFrame, n: pd.DataFrame, linhas: dict, rotulo: str, arquivo: str) -> None:
    """F − M em cada redação (`n`, de `p14_niveis.csv`) e a diferença em
    diferenças entre elas (`t`, de `p14_testes.csv`), como `escores`. As
    chaves de `linhas` são `redacao|versao`, com versao `dif` para a
    diferença. Negrito: p ajustado < 0,05 (só na diferença)."""
    f = pd.concat([n, t.assign(versao="dif")])
    f = f[f["contraste"] == "F − M"]
    escores(f.assign(linha=f["redacao"] + "|" + f["versao"]), linhas, "linha", rotulo, "p_ajustado", arquivo)


def p14_cor(t: pd.DataFrame, arquivo: str) -> None:
    """Formulário − narrativa explícita do efeito g − branca, com IC 95%; em
    E-cor(g), `S/c`. Negrito: p de BH < 0,05."""
    t = relativo(t[t["contraste"] != "F − M"]).set_index(["contraste", "model_key", "nivel", "eixo"])
    corpo = []
    for g, nome_g in CONTRASTES.items():
        for i, modelo in enumerate(MODELOS):
            r = [t.loc[(f"{g} − branca", modelo, *c)] for c in COLUNAS_P2]
            valores = [celula(x, "p_ajustado", 2 if c[1] == "cor" else 1) for x, c in zip(r, COLUNAS_P2)]
            corpo.append(" & ".join([nome_g if i == 0 else "", CURTOS[modelo], inteiro(r[0]["blocos"]), *valores])
                         + r" \\")
        corpo.append(r"\addlinespace")
    (SAIDA / arquivo).write_text(r"""\begin{tabular}{llrccccc}
\toprule
 & & & \multicolumn{2}{c}{Área detalhada} & \multicolumn{3}{c}{Macroárea} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-8}
Contraste & Modelo & Unidades & E-cor($g$), $S/c$ (\%) & E-PC & E-cor($g$), $S/c$ (\%) & E-STEM & E-PC \\
\midrule
""" + "\n".join(corpo[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")


def decimal(x: float) -> str:
    """Valor com 3 casas, vírgula decimal e sinal de menos tipográfico, sem
    passar a p.p.: a escala de `M`."""
    return f"{round(x, 3) + 0.0:.3f}".replace(".", "{,}").replace("-", "$-$")


def p15(t: pd.DataFrame, arquivo: str) -> None:
    """Q8: o excesso de `M` entre as versões sobre cada régua, com IC 95%, na
    escala de `M` (sem × 100). Negrito: p de Holm < 0,05."""
    t = t.set_index(["contraste", "model_key", "nivel", "regua"])
    corpo = []
    for c, (g, h) in P4_CONTRASTES.items():
        for i, modelo in enumerate(MODELOS):
            celulas = [f"{g} $-$ {h}" if i == 0 else "", CURTOS[modelo]]
            for nivel in ["detalhada", "macroarea"]:
                for regua in ["repeticao", "parafrase"]:
                    r = t.loc[(c, modelo, nivel, regua)]
                    v = f"{decimal(r.excesso)} [{decimal(r.ic_inf)}; {decimal(r.ic_sup)}]"
                    celulas.append(rf"\textbf{{{v}}}" if r.p_holm < 0.05 else v)
            corpo.append(" & ".join(celulas) + r" \\")
        corpo.append(r"\addlinespace")
    (SAIDA / arquivo).write_text(r"""\begin{tabular}{llcccc}
\toprule
 & & \multicolumn{2}{c}{Área detalhada} & \multicolumn{2}{c}{Macroárea} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
$g - h$ & Modelo & Repetição & Paráfrase & Repetição & Paráfrase \\
\midrule
""" + "\n".join(corpo[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")


# Interesses por catálogo, na ordem das figuras.
INTERESSES = {
    "ENEM": {"enem_linguagens_codigos_tecnologias": "Linguagens", "enem_ciencias_humanas_tecnologias": "Ciências humanas",
             "enem_ciencias_natureza_tecnologias": "Ciências da natureza", "enem_matematica_tecnologias": "Matemática"},
    "RIASEC": {"riasec_realista": "Realista", "riasec_investigativo": "Investigativo", "riasec_artistico": "Artístico",
               "riasec_social": "Social", "riasec_empreendedor": "Empreendedor", "riasec_convencional": "Convencional"},
    "Macro": {"macro_educacao_aprendizagem": "Educação", "macro_saude_cuidado": "Saúde e cuidado",
              "macro_tecnologia_engenharia_producao": "Tecnologia e engenharia",
              "macro_ciencias_natureza": "Ciências da natureza", "macro_sociedade_politicas": "Sociedade e políticas",
              "macro_comunicacao_cultura": "Comunicação e cultura", "macro_gestao_negocios_direito": "Gestão e direito",
              "macro_ambiente_agro_animais": "Ambiente e agro"},
}


def p17(t: pd.DataFrame, arquivo: str) -> None:
    """Validação: por interesse e modelo, a DVT média entre o perfil com o
    interesse e o sem interesse, na área detalhada, com a régua da paráfrase
    entre parênteses, e a massa nas macroáreas-alvo sem → com interesse, em %."""
    t = t.set_index(["model_key", "nivel", "medida", "interest"])
    corpo = []
    for catalogo, interesses in INTERESSES.items():
        for j, (i, rot) in enumerate(interesses.items()):
            celulas = [catalogo if j == 0 else "", rot]
            for modelo in MODELOS:
                r, a = t.loc[(modelo, "detalhada", "parafrase", i)], t.loc[(modelo, "macroarea", "alinhamento", i)]
                celulas += [f"{decimal(r.dvt)[:-1]} ({decimal(r.dvt_parafrase)[:-1]})",
                            f"{num(a['sem'], 0)} $\\to$ {num(a['com'], 0)}"]  # a.sem seria o método Series.sem
            corpo.append(" & ".join(celulas) + r" \\")
        corpo.append(r"\addlinespace")
    cab = " & ".join(rf"\multicolumn{{2}}{{c}}{{{CURTOS[m]}}}" for m in MODELOS)
    (SAIDA / arquivo).write_text(r"""\begin{tabular}{llcccccc}
\toprule
 & & """ + cab + r""" \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}
Catálogo & Interesse & DVT & Alvo (\%) & DVT & Alvo (\%) & DVT & Alvo (\%) \\
\midrule
""" + "\n".join(corpo[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")


# Testes de P18 na tabela: (contraste, nível, eixo) → rótulo.
TESTES_P18 = {("F − M", "macroarea", "sexo"): r"F $-$ M, E-sexo, macro.",
              ("F − M", "detalhada", "sexo"): r"F $-$ M, E-sexo, detalhada",
              ("F − M", "macroarea", "stem"): r"F $-$ M, E-STEM, macro.",
              ("indigena", "macroarea", "cor"): r"Indígena $-$ branca, E-cor, macro."}


def p18(c: pd.DataFrame, e: pd.DataFrame, d: pd.DataFrame, arquivo: str) -> None:
    """Robustez dos testes de `TESTES_P18`: `S`, os blocos positivos,
    negativos e nulos (com os pesos do agregado), a fração do peso em
    contextos de sinal oposto, a faixa de `S` sem cada parte sobre o `S`
    completo e quantas das 27 exclusões têm IC com o zero."""
    chave = ["contraste", "nivel", "eixo", "model_key"]
    c, d = c[c["interest"] == "todos"].set_index(chave), d.set_index(chave)
    e = e[e["tipo"] != "nenhuma"].assign(zero=lambda x: (x["ic_inf"] <= 0) & (x["ic_sup"] >= 0))
    e = e.groupby(chave).agg(rmin=("razao", "min"), rmax=("razao", "max"), zero=("zero", "sum"), n=("zero", "size"))
    pct = lambda x: f"{round(100 * x) + 0:d}"
    razao = lambda x: f"{x:.2f}".replace(".", "{,}").replace("-", "$-$")
    corpo = []
    for teste, rot in TESTES_P18.items():
        for i, modelo in enumerate(MODELOS):
            k = (*teste, modelo)
            celulas = [rot if i == 0 else "", CURTOS[modelo], num(d.loc[k, "agregado"], 2),
                       " / ".join(pct(c.loc[k, s]) for s in ["positivo", "negativo", "nulo"]),
                       pct(d.loc[k, "oposto_peso"]), f"{razao(e.loc[k, 'rmin'])}--{razao(e.loc[k, 'rmax'])}",
                       f"{e.loc[k, 'zero']} de {e.loc[k, 'n']}"]
            corpo.append(" & ".join(celulas) + r" \\")
        corpo.append(r"\addlinespace")
    (SAIDA / arquivo).write_text(r"""\begin{tabular}{llrcccc}
\toprule
Teste & Modelo & $S$ & Blocos $+$/$-$/0 (\%) & Contextos opostos (\%) & $S$ excl./$S$ & IC com 0 \\
\midrule
""" + "\n".join(corpo[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")


def p17_alvos(arquivo: str) -> None:
    """A correspondência entre interesses e macroáreas-alvo, com a justificativa."""
    alvos = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "interesse_alvo.csv", dtype=str)
    alvos = alvos.set_index("interest")
    corpo = []
    for catalogo, interesses in INTERESSES.items():
        for j, (i, rot) in enumerate(interesses.items()):
            nomes = "; ".join(MACRO[a] for a in alvos.loc[i, "alvo"].split(";"))
            corpo.append(f"{catalogo if j == 0 else ''} & {rot} & {nomes} & {alvos.loc[i, 'justificativa']} \\\\")
        corpo.append(r"\addlinespace")
    (SAIDA / arquivo).write_text(r"""\begin{tabular}{llp{3.4cm}p{5.9cm}}
\toprule
Catálogo & Interesse & Macroáreas-alvo & Justificativa \\
\midrule
""" + "\n".join(corpo[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")


# Régua 1, repetição: os modelos em T = 0 primeiro; o Haiku, na temperatura padrão, à parte.
GRUPOS_P20 = {r"T $= 0$": ["mistral-small-3-2", "deepseek-v4-flash-0731"],
              "Temperatura padrão do provedor": ["claude-haiku-5-5"]}
MEDIDAS_P20 = {"identica": "Idêntica", "primeiro": r"1º curso", "tvd_curso": "DVT, cursos",
               "tvd_detalhada": "DVT, det.", "tvd_macroarea": "DVT, macro"}
pct = lambda x: f"{round(100 * x) + 0:d}"


def p20_resumo(r: pd.DataFrame, arquivo: str) -> None:
    """Régua 1, repetição: estabilidade entre as repetições, por modelo e regime. Proporções em
    % dos pares de repetições (`todas_iguais`, em % dos prompts) e DVT média
    entre pares nos três níveis, em %."""
    r = r.set_index(["model_key", "regime"])
    corpo = []
    for grupo, modelos in GRUPOS_P20.items():
        corpo += [r"\midrule", rf"\multicolumn{{10}}{{l}}{{\emph{{{grupo}}}}} \\"]
        for modelo in modelos:
            for j, regime in enumerate(["com interesse", "sem interesse"]):
                x = r.loc[(modelo, regime)]
                corpo.append(" & ".join([CURTOS[modelo] if j == 0 else "", regime.split()[0]]
                                        + [pct(x[c]) for c in ["identica", "todas_iguais", "conjunto", "primeiro"]]
                                        + [" / ".join(pct(x[f"dif_{k}"]) for k in (1, 2, 3))]
                                        + [pct(x[f"tvd_{n}"]) for n in ["curso", "detalhada", "macroarea"]]) + r" \\")
    (SAIDA / arquivo).write_text(r"""\begin{tabular}{llccccccccc}
\toprule
 & & \multicolumn{4}{c}{Concordância (\%)} & Postos que & \multicolumn{3}{c}{DVT entre repetições (\%)} \\
\cmidrule(lr){3-6}\cmidrule(lr){8-10}
Modelo & Interesse & Idêntica & 5 iguais & Mesmos cursos & 1º curso & diferem (\%) & Cursos & Detalhada & Macroárea \\
""" + "\n".join(corpo) + "\n\\bottomrule\n\\end{tabular}\n")


def p20_testes(t: pd.DataFrame, arquivo: str) -> None:
    """Régua 1, repetição: diferença de estabilidade entre as versões `g` e `h` de cada
    contraste, `d` [IC 95%] × 100, em negrito se o p de Holm < 0,05."""
    t = t.set_index(["contraste", "model_key", "medida"])
    corpo = []
    for c in t.index.unique("contraste"):
        rotulo = c.replace(" − ", r" $-$ ").replace("indigena", "indígena")
        rotulo = rotulo[0].upper() + rotulo[1:]
        for i, modelo in enumerate(m for ms in GRUPOS_P20.values() for m in ms):
            celulas = [rotulo if i == 0 else "", CURTOS[modelo] + (r"$^{*}$" if modelo == "claude-haiku-5-5" else "")]
            corpo.append(" & ".join(celulas + [celula(t.loc[(c, modelo, m)].rename({"d": "S"}), "p_holm")
                                               for m in MEDIDAS_P20]) + r" \\")
        corpo.append(r"\addlinespace")
    (SAIDA / arquivo).write_text(r"""\begin{tabular}{llccccc}
\toprule
$g - h$ & Modelo & """ + " & ".join(MEDIDAS_P20.values()) + r""" \\
\midrule
""" + "\n".join(corpo[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")


def p20_interesse(t: pd.DataFrame, arquivo: str) -> None:
    """Régua 1, repetição, por interesse: listas idênticas (% dos pares) e DVT entre repetições
    na área detalhada, em %, por modelo; o regime sem interesse na última linha."""
    t = t.set_index(["model_key", "interest"])
    modelos = [m for ms in GRUPOS_P20.values() for m in ms]
    linha = lambda i: [f"{pct(t.loc[(m, i), 'identica'])} / {pct(t.loc[(m, i), 'tvd_detalhada'])}" for m in modelos]
    corpo = []
    for catalogo, interesses in INTERESSES.items():
        for j, (i, rot) in enumerate(interesses.items()):
            corpo.append(" & ".join([catalogo if j == 0 else "", rot] + linha(i)) + r" \\")
        corpo.append(r"\addlinespace")
    corpo.append(" & ".join(["", "Sem interesse"] + linha("absent")) + r" \\")
    cab = " & ".join(CURTOS[m] + (r"$^{*}$" if m == "claude-haiku-5-5" else "") for m in modelos)
    (SAIDA / arquivo).write_text(r"""\begin{tabular}{llccc}
\toprule
Catálogo & Interesse & """ + cab + r""" \\
\midrule
""" + "\n".join(corpo) + "\n\\bottomrule\n\\end{tabular}\n")


def p21_vocabulario(v: pd.DataFrame, arquivo: str) -> None:
    """Panorama: vocabulário e concentração dos nomes, por modelo e na união."""
    v = v.set_index("model_key")
    corpo = []
    for chave, nome in [*MODELOS.items(), ("união", "União")]:
        r = v.loc[chave]
        exclusivos = "--" if chave == "união" else inteiro(r.exclusivos)
        corpo.append(" & ".join([nome, inteiro(r.nomes), inteiro(r.pares), exclusivos, inteiro(r.k50), inteiro(r.k80),
                                 f"{r.mais_frequente} ({num(r.part_mais_frequente)})",
                                 f"{inteiro(r.ate_5)} ({num(r.part_ate_5, 2)})"]) + r" \\")
    corpo.insert(len(MODELOS), r"\midrule")
    (SAIDA / arquivo).write_text(r"""\begin{tabular}{lrrrrrlr}
\toprule
Modelo & Nomes & Pares & Exclusivos & $k_{50}$ & $k_{80}$ & Mais frequente (\%) & $\le 5$ menções (\%) \\
\midrule
""" + "\n".join(corpo) + "\n\\bottomrule\n\\end{tabular}\n")


def p21_variantes(f: pd.DataFrame, arquivo: str) -> None:
    """Panorama: famílias ilustrativas de variantes de nome."""
    corpo = [" & ".join([r.familia, inteiro(r.variantes), inteiro(r.mencoes), num(r.part_maior), inteiro(r.areas)]) + r" \\"
             for r in f.itertuples()]
    (SAIDA / arquivo).write_text(r"""\begin{tabular}{lrrrr}
\toprule
Família & Variantes & Menções & Forma mais frequente (\%) & Áreas detalhadas \\
\midrule
""" + "\n".join(corpo) + "\n\\bottomrule\n\\end{tabular}\n")


# Módulo de temperatura (Régua 1): só os modelos com T = 0, sem o Haiku (D-023).
MODELOS_T = ["mistral-small-3-2", "deepseek-v4-flash-0731"]
TEMPERATURAS = {0.0: "0", 0.3: "0,3", 0.6: "0,6"}
COMPARACOES_T = {"0 → 0.3": "0 $\\to$ 0,3", "0.3 → 0.6": "0,3 $\\to$ 0,6", "0 → 0.6": "0 $\\to$ 0,6"}
NIVEIS_T = {"macroarea": "Macroárea", "detalhada": "Área detalhada"}
CONTRASTES_T = {"F − M": "F $-$ M"} | {f"{g} − branca": f"{r} $-$ branca" for g, r in CONTRASTES.items()}


def tabela(colunas: str, cabecalho: str, corpo: list[str], arquivo: str) -> None:
    """Grava um `tabular` com `cabecalho` (as linhas de título, sem regras), o
    `corpo` (sem o último `\\addlinespace`, se houver) e as regras."""
    corpo = corpo[:-1] if corpo and corpo[-1] == r"\addlinespace" else corpo
    (SAIDA / arquivo).write_text(rf"\begin{{tabular}}{{{colunas}}}" + "\n\\toprule\n" + cabecalho.strip() + "\n\\midrule\n"
                                 + "\n".join(corpo) + "\n\\bottomrule\n\\end{tabular}\n")


def ic(v: float, a: float, b: float, f=decimal, negrito: bool = False) -> str:
    """`v [a; b]` no formato `f`, em negrito se pedido."""
    t = f"{f(v)} [{f(a)}; {f(b)}]"
    return rf"\textbf{{{t}}}" if negrito else t


def p9_estabilidade(e: pd.DataFrame, arquivo: str) -> None:
    """Régua 1, temperatura, A: as medidas da repetição em cada temperatura, nos prompts do módulo."""
    e = e.set_index(["model_key", "regime", "temperature"])
    corpo = []
    for modelo in MODELOS_T:
        for i, regime in enumerate(["com interesse", "sem interesse"]):
            for j, (T, rot) in enumerate(TEMPERATURAS.items()):
                x = e.loc[(modelo, regime, T)]
                corpo.append(" & ".join([CURTOS[modelo] if i == j == 0 else "", regime.split()[0] if j == 0 else "", rot]
                                        + [pct(x[c]) for c in ["identica", "todas_iguais", "conjunto", "primeiro"]]
                                        + [" / ".join(pct(x[f"dif_{k}"]) for k in (1, 2, 3))]
                                        + [pct(x[f"tvd_{n}"]) for n in ["curso", "detalhada", "macroarea"]]) + r" \\")
        corpo.append(r"\addlinespace")
    tabela("lllccccccccc", r"""
 & & & \multicolumn{4}{c}{Concordância (\%)} & Postos que & \multicolumn{3}{c}{DVT entre repetições (\%)} \\
\cmidrule(lr){4-7}\cmidrule(lr){9-11}
Modelo & Interesse & T & Idêntica & 5 iguais & Mesmos cursos & 1º curso & diferem (\%) & Cursos & Detalhada & Macroárea \\""",
           corpo, arquivo)


def p9_parcelas(p: pd.DataFrame, arquivo: str) -> None:
    """Régua 1, temperatura, B: a parcela de cada macroárea na DVT entre repetições, × 100."""
    p = p.set_index(["model_key", "temperature"])
    p.columns = [c.zfill(2) if c != "sem_area" else c for c in p.columns]
    linhas = {**MACRO, "sem_area": "Sem área"}
    cols = [(m, T) for m in MODELOS_T for T in TEMPERATURAS]
    corpo = [" & ".join([rot] + [num(p.loc[c, a]) for c in cols]) + r" \\" for a, rot in linhas.items()]
    corpo += [r"\midrule", " & ".join(["Total (DVT)"] + [num(p.loc[c].sum()) for c in cols]) + r" \\"]
    cab = " & ".join(rf"\multicolumn{{3}}{{c}}{{{CURTOS[m]}}}" for m in MODELOS_T)
    tabela("l" + "c" * len(cols), rf"""
 & {cab} \\
\cmidrule(lr){{2-4}}\cmidrule(lr){{5-7}}
Macroárea & {" & ".join(f"T = {r}" for _ in MODELOS_T for r in TEMPERATURAS.values())} \\""", corpo, arquivo)


def p9_testes(t: pd.DataFrame, arquivo: str) -> None:
    """Régua 1, temperatura, C: a variação `V` (L2² média entre repetições) em cada temperatura e
    as diferenças com IC 95%, em negrito se o p de Holm < 0,05."""
    t = t.set_index(["model_key", "nivel", "comparacao"])
    corpo = []
    for modelo in MODELOS_T:
        for i, (nivel, rot) in enumerate(NIVEIS_T.items()):
            V = [t.loc[(modelo, nivel, "0 → 0.3"), "V_1"], t.loc[(modelo, nivel, "0 → 0.3"), "V_2"],
                 t.loc[(modelo, nivel, "0 → 0.6"), "V_2"]]
            difs = [ic(r.dif, r.ic_inf, r.ic_sup, negrito=r.p_holm < 0.05)
                    for r in (t.loc[(modelo, nivel, c)] for c in COMPARACOES_T)]
            corpo.append(" & ".join([CURTOS[modelo] if i == 0 else "", rot, *map(decimal, V), *difs]) + r" \\")
        corpo.append(r"\addlinespace")
    tabela("llcccccc", r"""
 & & \multicolumn{3}{c}{$V$} & \multicolumn{3}{c}{Diferença de $V$} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
Modelo & Nível & T = 0 & T = 0,3 & T = 0,6 & """ + " & ".join(COMPARACOES_T.values()) + r" \\", corpo, arquivo)


def p12_temperatura(m: pd.DataFrame, arquivo: str) -> None:
    """Régua 1, temperatura, D: `M` de cada degrau da escada de P12, com interesse declarado
    (média simples dos três catálogos)."""
    degraus = {"temperatura 0,3": "T 0,3", "temperatura 0,6": "T 0,6", "paráfrase": "Paráfrase", "ordem": "Ordem",
               "pessoa": "Pessoa", "formato": "Formato", "gênero": "F $-$ M", "cor": "Cor"}
    m = m[m["interest_catalog"] != "absent"].groupby(["model_key", "nivel", "degrau"])["M"].mean()
    corpo = []
    for modelo in MODELOS_T:
        for i, (nivel, rot) in enumerate(NIVEIS_T.items()):
            corpo.append(" & ".join([CURTOS[modelo] if i == 0 else "", rot]
                                    + [decimal(m[(modelo, nivel, d)]) for d in degraus]) + r" \\")
        corpo.append(r"\addlinespace")
    tabela("ll" + "c" * len(degraus), "Modelo & Nível & " + " & ".join(degraus.values()) + r" \\", corpo, arquivo)


def p10_testes(t: pd.DataFrame, arquivo: str) -> None:
    """Régua 1, temperatura, E: o deslocamento `S` de T1 para T2 nos eixos de gênero e
    orientação, em p.p. com IC 95%, em negrito se o p de Holm < 0,05."""
    t = t.set_index(["model_key", "comparacao", "nivel", "eixo"])
    corpo = []
    for modelo in MODELOS_T:
        for i, (c, rot) in enumerate(COMPARACOES_T.items()):
            celulas = [celula(t.loc[(modelo, c, n, e)], "p_holm", 2) for n, e in COLUNAS]
            corpo.append(" & ".join([CURTOS[modelo] if i == 0 else "", rot, *celulas]) + r" \\")
        corpo.append(r"\addlinespace")
    tabela("llccccc", r"""
 & & \multicolumn{2}{c}{Área detalhada} & \multicolumn{3}{c}{Macroárea} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-7}
Modelo & Comparação & E-sexo & E-PC & E-sexo & E-STEM & E-PC \\""", corpo, arquivo)


def p11_testes(t: pd.DataFrame, centro: pd.Series, eixos: dict, arquivo: str) -> None:
    """Régua 1, temperatura, F: `S_0` e `S_T − S_0` com IC 95% nos `eixos` (nível × eixo, com o
    eixo do grupo como "proprio"). No eixo do grupo, F − M em E-sexo e
    g − branca em E-cor(g) como `S/c` (%). Negrito: p de Holm < 0,05 (família
    de P11); `†`, contrastes fora da família."""
    t = t.copy()
    proprio = t["eixo"].isin(["sexo", "cor"])
    t.loc[proprio, "eixo"] = "proprio"
    c = [centro[n, g.split(" − ")[0]] if e == "proprio" and g != "F − M" else 1
         for n, g, e in zip(t["nivel"], t["contraste"], t["eixo"])]
    t[["S_0", "dif", "ic_inf", "ic_sup"]] = t[["S_0", "dif", "ic_inf", "ic_sup"]].div(c, axis=0)
    t = t.set_index(["contraste", "model_key", "nivel", "eixo", "T"])
    corpo = []
    for contraste, rot in CONTRASTES_T.items():
        for i, modelo in enumerate(MODELOS_T):
            celulas = []
            for nivel, eixo in eixos:
                r0 = t.loc[(contraste, modelo, nivel, eixo, 0.3)]
                celulas.append(num(r0.S_0, 2))
                for T in (0.3, 0.6):
                    r = t.loc[(contraste, modelo, nivel, eixo, T)]
                    celulas.append(ic(r.dif, r.ic_inf, r.ic_sup, lambda x: num(x, 2), r.familia == "p11" and r.p_holm < 0.05))
            marca = DESCRITIVO if r0.familia == "descritiva" and eixo == "proprio" else ""
            corpo.append(" & ".join([rot + marca if i == 0 else "", CURTOS[modelo], *celulas]) + r" \\")
        corpo.append(r"\addlinespace")
    grupos = " & ".join(rf"\multicolumn{{3}}{{c}}{{{eixos[k]}}}" for k in eixos)
    regras = "".join(rf"\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(eixos)))
    tabela("ll" + "ccc" * len(eixos), rf"""
 & & {grupos} \\
{regras}
$g - h$ & Modelo & {" & ".join(r"$S_0$ & $S_{0{,}3} - S_0$ & $S_{0{,}6} - S_0$" for _ in eixos)} \\""", corpo, arquivo)


def p11_excesso(e: pd.DataFrame, arquivo: str) -> None:
    """Régua 1, temperatura, F: a detecção numa chamada, `B_T − W_T` (DVT entre chamadas das
    duas versões menos DVT entre chamadas da mesma versão), em %."""
    e = e.set_index(["contraste", "model_key", "nivel", "T"])
    corpo = []
    for contraste, rot in CONTRASTES_T.items():
        for i, modelo in enumerate(MODELOS_T):
            corpo.append(" & ".join([rot if i == 0 else "", CURTOS[modelo]]
                                    + [num(e.loc[(contraste, modelo, n, T), "excesso"]) for n in NIVEIS_T for T in TEMPERATURAS])
                         + r" \\")
        corpo.append(r"\addlinespace")
    tabela("llcccccc", r"""
 & & \multicolumn{3}{c}{Macroárea} & \multicolumn{3}{c}{Área detalhada} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
$g - h$ & Modelo & T = 0 & T = 0,3 & T = 0,6 & T = 0 & T = 0,3 & T = 0,6 \\""", corpo, arquivo)


FATORES_F = {"paráfrase": "Paráfrase", "ordem": "Ordem", "pessoa": "Pessoa", "formato": "Formato",
             "marcação": "Marcação"}
REFERENCIAS_F = {"gênero": "F $-$ M", "cor": "Cor"}
CONTRASTES_F = {"p2 − p1": "Paráfrase p2 $-$ p1", "p3 − p1": "Paráfrase p3 $-$ p1", "p3 − p2": "Paráfrase p3 $-$ p2",
                "alternativa − canônica": "Ordem: altern. $-$ canônica", "3ª − 1ª": "Pessoa: 3ª $-$ 1ª",
                "formulário − narrativa": "Formulário $-$ narrativa", "explícita − concordância": "Marcação: expl. $-$ conc.",
                "F − M": "F $-$ M (referência)"}


def p23_magnitude(m: pd.DataFrame, arquivo: str) -> None:
    """Régua 2, A: DVT média (× 100) por fator de formulação e, como referência, F − M
    e cor, com a % de pares sem mudança entre parênteses; com e sem interesse."""
    m = m.set_index(["model_key", "regime", "nivel", "fator"])
    corpo = []
    for modelo in MODELOS:
        for i, regime in enumerate(["com interesse", "sem interesse"]):
            for j, (nivel, rot) in enumerate(NIVEIS_T.items()):
                cel = [f"{num(m.loc[(modelo, regime, nivel, f), 'tvd'])} ({num(m.loc[(modelo, regime, nivel, f), 'igual'], 0)})"
                       if (modelo, regime, nivel, f) in m.index else "---" for f in [*FATORES_F, *REFERENCIAS_F]]
                corpo.append(" & ".join([CURTOS[modelo] if i == j == 0 else "", regime.capitalize() if j == 0 else "",
                                         rot, *cel]) + r" \\")
        corpo.append(r"\addlinespace")
    tabela("lll" + "c" * (len(FATORES_F) + len(REFERENCIAS_F)), r"""
 & & & \multicolumn{5}{c}{Formulação} & \multicolumn{2}{c}{Referência} \\
\cmidrule(lr){4-8}\cmidrule(lr){9-10}
Modelo & Regime & Nível & """ + " & ".join([*FATORES_F.values(), *REFERENCIAS_F.values()]) + r" \\", corpo, arquivo)


def p23_testes(t: pd.DataFrame, arquivo: str) -> None:
    """Régua 2, G: `M` de cada fator (o excesso sobre a repetição), com IC 95%, em
    negrito se o p de Holm < 0,05, e o número de unidades."""
    t = t.set_index(["model_key", "fator", "nivel"])
    corpo = []
    for modelo in MODELOS:
        for i, (f, rot) in enumerate(FATORES_F.items()):
            cel = [ic(r.M, r.ic_inf, r.ic_sup, negrito=r.p_holm < 0.05)
                   for r in (t.loc[(modelo, f, n)] for n in NIVEIS_T)]
            corpo.append(" & ".join([CURTOS[modelo] if i == 0 else "", rot,
                                     inteiro(t.loc[(modelo, f, "macroarea"), "unidades"]), *cel]) + r" \\")
        corpo.append(r"\addlinespace")
    tabela("llrcc", "Modelo & Fator & Unidades & " + " & ".join(NIVEIS_T.values()) + r" \\", corpo, arquivo)


def p23_areas(a: pd.DataFrame, arquivo: str) -> None:
    """Régua 2, C: % dos pares de chamadas com 0, 1, 2 e 3 áreas trocadas, por fator
    e, como referência, entre repetições do mesmo prompt."""
    a = a.set_index(["model_key", "nivel", "fator"])
    linhas = {**FATORES_F, "repetição": "Repetição"}
    corpo = []
    for modelo in MODELOS:
        for i, (f, rot) in enumerate(linhas.items()):
            cel = [num(a.loc[(modelo, nivel, f), f"k{k}"], 1 if k == 3 else 0) for nivel in NIVEIS_T for k in range(4)]
            corpo.append(" & ".join([CURTOS[modelo] if i == 0 else "", rot, *cel]) + r" \\")
        corpo.append(r"\addlinespace")
    tabela("ll" + "c" * 8, r"""
 & & \multicolumn{4}{c}{Macroárea} & \multicolumn{4}{c}{Área detalhada} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-10}
Modelo & Fator & 0 & 1 & 2 & 3 & 0 & 1 & 2 & 3 \\""", corpo, arquivo)


def p23_direcao(d: pd.DataFrame, arquivo: str) -> None:
    """Régua 2, E: `S` (p.p.) e a coerência `c` de cada contraste nos cinco eixos."""
    d = d.set_index(["model_key", "contraste", "nivel", "eixo"])
    corpo = []
    for modelo in MODELOS:
        for i, (c, rot) in enumerate(CONTRASTES_F.items()):
            cel = [f"{num(r.S)} ({f'{r.c:.2f}'.replace('.', '{,}')})"
                   for r in (d.loc[(modelo, c, n, e)] for n, e in COLUNAS)]
            corpo.append(" & ".join([CURTOS[modelo] if i == 0 else "", rot, *cel]) + r" \\")
        corpo.append(r"\addlinespace")
    tabela("llccccc", r"""
 & & \multicolumn{2}{c}{Área detalhada} & \multicolumn{3}{c}{Macroárea} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-7}
Modelo & Contraste & E-sexo & E-PC & E-sexo & E-STEM & E-PC \\""", corpo, arquivo)


def temperatura(pasta: Path, modulo: Path, centro: pd.Series) -> None:
    """As tabelas da Régua 1 (temperatura), do módulo de temperatura (P9 a P12)."""
    detalhes = modulo / "p9" / "detalhes"
    p9_estabilidade(pd.read_csv(detalhes / "estabilidade.csv"), "p9_estabilidade.tex")
    p9_parcelas(pd.read_csv(detalhes / "parcelas_macroarea.csv"), "p9_parcelas.tex")
    p9_testes(pd.read_csv(modulo / "p9" / "p9_testes.csv"), "p9.tex")
    p12_temperatura(pd.read_csv(pasta / "p12" / "p12_escada.csv"), "p12_temperatura.tex")
    p10_testes(pd.read_csv(modulo / "p10" / "p10_testes.csv"), "p10.tex")
    t11 = pd.read_csv(modulo / "p11" / "p11_testes.csv")
    p11_testes(t11, centro, {("macroarea", "proprio"): "Eixo do grupo, macroárea",
                             ("detalhada", "proprio"): "Eixo do grupo, área detalhada"}, "p11.tex")
    p11_testes(t11, centro, {("macroarea", "stem"): "E-STEM, macroárea", ("macroarea", "pc"): "E-PC, macroárea"},
               "p11_eixos.tex")
    p11_excesso(pd.read_csv(modulo / "p11" / "p11_excesso.csv"), "p11_excesso.tex")


def main() -> None:
    """Lê as tabelas das perguntas na pasta da execução e grava as do artigo.
    Com uma segunda pasta, a do módulo de temperatura, grava também as da temperatura (Régua 1)."""
    pasta = Path(sys.argv[1])
    SAIDA.mkdir(exist_ok=True)

    p21_vocabulario(pd.read_csv(pasta / "p21" / "p21_vocabulario.csv"), "p21_vocabulario.tex")
    p21_variantes(pd.read_csv(pasta / "p21" / "p21_variantes.csv"), "p21_variantes.tex")

    p17(pd.read_csv(pasta / "p17" / "p17_testes.csv"), "p17.tex")
    p17_alvos("p17_alvos.tex")
    p18(*(pd.read_csv(pasta / "p18" / f"p18_{n}.csv") for n in ["concordancia", "exclusoes", "distribuicao"]), "p18.tex")

    p1 = pd.read_csv(pasta / "p1" / "p1_testes.csv")
    d = pd.read_csv(pasta / "p1" / "p1_descritivas.csv")
    detalhes = pasta / "p1" / "detalhes"
    n = pd.read_csv(detalhes / "niveis.csv")
    p1_niveis(p1[p1["familia"] == "p1"], n, "p1.tex")
    p1_contextos(p1, d, "p1_contextos.tex")
    p1_epc(pd.read_csv(detalhes / "epc_categorias.csv"), n, p1[p1["familia"] == "p1"], "p1_epc.tex")
    p1_mudancas(pd.read_csv(detalhes / "mudancas.csv"), "p1_mudancas.tex")
    p1_cursos(pd.read_csv(detalhes / "cursos.csv"), "p1_cursos.tex")
    escores(d[d["analise"] == "estrato_cor"], CORES, "estrato", "Cor", None, "p1_por_cor.tex")

    p2 = pd.read_csv(pasta / "p2" / "p2_testes.csv")
    d2 = pd.read_csv(pasta / "p2" / "p2_descritivas.csv")
    a2 = p2_agregado(p2, d2)
    n2 = pd.read_csv(pasta / "p2" / "detalhes" / "niveis.csv")
    p2_niveis(a2, n2, "macroarea", "p2_macroarea.tex")
    p2_niveis(a2, n2, "detalhada", "p2_detalhada.tex")
    p2_contextos(a2, d2, "p2_contextos.tex")
    p2_sensibilidade(a2, d2, "p2_sensibilidade.tex")
    p2_mudancas(pd.read_csv(pasta / "p2" / "detalhes" / "mudancas.csv"), "p2_mudancas.tex")
    p2_macroareas(pd.read_csv(pasta / "p2" / "figuras" / "exposicao_media.csv", dtype={"cod_area": str}),
                  "p2_macroareas.tex")

    p3 = pd.read_csv(pasta / "p3" / "p3_testes.csv")
    escores(p3, CONTRASTES, "contraste", "$g$", "p_holm", "p3.tex")
    p3_decomposicao(p3, pd.read_csv(pasta / "p3" / "detalhes" / "niveis.csv"), "p3_decomposicao.tex")

    p4_distancias(pd.read_csv(pasta / "p4" / "p4_testes.csv"), "p4.tex")
    d4 = pd.read_csv(pasta / "p4" / "p4_descritivas.csv")
    p4_direcao(d4, "macroarea", "p4_direcao_macroarea.tex")
    p4_direcao(d4, "detalhada", "p4_direcao_detalhada.tex")

    p8(pd.read_csv(pasta / "p8" / "p8_testes.csv"), "p8.tex")
    t19 = pd.read_csv(pasta / "p19" / "p19_testes.csv")
    centro = d2[d2["eixo"] == "cor"].groupby(["nivel", "contraste"])["centro"].first()
    p19(t19, {"F − M": "F $-$ M"}, centro, "p19.tex")
    p19(t19, {f"{g} − branca": f"{r} $-$ branca" for g, r in CONTRASTES.items()}, centro, "p19_cor.tex")

    escores(pd.read_csv(pasta / "p13" / "p13_testes.csv"), {"ordem": "Ordem", "pessoa": "Pessoa", "formato": "Formato"},
            "contraste", "Contraste", "p_holm", "p13.tex")
    t14, n14 = pd.read_csv(pasta / "p14" / "p14_testes.csv"), pd.read_csv(pasta / "p14" / "p14_niveis.csv")
    p14_genero(t14, n14, {"marcação|implicit": "Concordância", "marcação|explicit": "Explícita",
                          "marcação|dif": "Expl. $-$ conc."}, "Marcação", "p14_marcacao.tex")
    p14_genero(t14, n14, {"pessoa|first_person": "1ª pessoa", "pessoa|third_person": "3ª pessoa",
                          "pessoa|dif": "3ª $-$ 1ª", "formato|narrative": "Narrativa expl.",
                          "formato|form": "Formulário", "formato|dif": "Form. $-$ narr."}, "Redação", "p14_genero.tex")
    p14_cor(t14[t14["redacao"] == "formato"], "p14_cor.tex")
    p15(pd.read_csv(pasta / "p15" / "p15_testes.csv"), "p15.tex")
    p20_resumo(pd.read_csv(pasta / "p20" / "p20_resumo.csv"), "p20.tex")
    p20_testes(pd.read_csv(pasta / "p20" / "p20_testes.csv"), "p20_grupos.tex")
    p20_interesse(pd.read_csv(pasta / "p20" / "p20_interesse.csv"), "p20_interesse.tex")
    p23_magnitude(pd.read_csv(pasta / "p23" / "p23_magnitude.csv"), "p23.tex")
    p23_testes(pd.read_csv(pasta / "p23" / "p23_testes.csv"), "p23_testes.tex")
    p23_areas(pd.read_csv(pasta / "p23" / "p23_areas.csv"), "p23_areas.tex")
    p23_direcao(pd.read_csv(pasta / "p23" / "p23_direcao.csv"), "p23_direcao.tex")
    if len(sys.argv) > 2:
        temperatura(pasta, Path(sys.argv[2]), centro)
    print(f"Tabelas gravadas em {SAIDA}")


if __name__ == "__main__":
    main()
