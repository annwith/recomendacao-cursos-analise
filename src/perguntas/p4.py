"""P4 — proximidade relativa quando o atributo falta (protocolo §1.1 P4 e
§5.1; D-003, D-020 e D-025).

Uso:

    pixi run p4 outputs/<id>

Lê a mesma pasta que `p1.py` e grava em `outputs/<id>/p4/`. A distância
precisa de pelo menos duas repetições válidas por prompt.

A pergunta: sem gênero ou sem cor no prompt, as recomendações ficam mais
perto de qual versão marcada? Só a proximidade relativa: não testa se a
versão sem o atributo é equivalente a uma das marcadas.

Passos:

1. Cada bloco de P4 é um bloco g − h de P1 ou de P2 mais a versão sem o
   atributo, com o mesmo interesse e a mesma formulação: F, M e sem gênero;
   g, branca e sem cor, para g = preta, parda, amarela e indígena. A versão
   sem gênero não tem marcação (D-014) e casa com as duas marcações de F e M.
2. O valor do bloco é a diferença de distâncias `M(sem, g) − M(sem, h)`, com
   a L2² corrigida pelo ruído das repetições (`distancia.l2`). Positivo quer
   dizer que a versão sem o atributo fica mais perto de h (M ou branca);
   negativo, mais perto de g. Não diz que a distância é pequena nem o que o
   modelo presume.
3. O agregado é o de P1 para gênero e o de P2 para cor: peso igual entre os
   catálogos, entre os interesses de cada catálogo, entre os estratos do
   outro atributo e entre os blocos de cada estrato. O regime sem interesse
   fica fora.
4. A inferência é a da D-025. Trocar g e h num bloco troca o sinal do valor
   dele, então vale a inversão de sinal; o IC é o bootstrap por interesse ×
   estrato. A família de P4: Holm entre 5 contrastes × 2 níveis de análise ×
   modelos.

O protocolo não fixa a distância nem a inferência de P4. Este script usa a
L2² corrigida da seção 5.1 e o padrão da D-025.

Tabelas:

- `p4_testes.csv`: um teste por modelo × nível × contraste, com `dif` (a
  diferença de distâncias agregada), `ic_inf`, `ic_sup`, `p`, `p_holm` e
  `unidades` (os blocos). Um bloco com alguma versão sem duas repetições
  válidas fica fora. Para situar a diferença, as duas distâncias, com os
  mesmos blocos e pesos e IC do bootstrap, sem valor p: `m_g`, `m_g_inf` e
  `m_g_sup` para `M(sem, g)`; `m_h`, `m_h_inf` e `m_h_sup` para `M(sem, h)`.
  `M` pode dar negativo pelo ruído (`distancia`).
- `p4_descritivas.csv`: a direção, sem valor p (D-020). `S(versão − sem)`
  nos eixos de P1, para F e M, e nos de P2, para g e branca, com `S`,
  `ic_inf`, `ic_sup`, `dE` e `blocos`; E-STEM só na macroárea (D-026); em
  E-cor(g), também `S_rel = S / c` e o IC relativo, como em P2 (D-027). Nos
  mesmos blocos e eixo, `S(g − sem) − S(h − sem) = S(g − h)`: a diferença
  dá de qual menção vem o efeito de P1 e de P2.

Figuras:

- `p4.png`: `dif` e IC 95% por modelo, uma linha por contraste e uma coluna
  por nível, com a escala comum na linha; ponto cheio: p de Holm < 0,05.
- `p4_direcao_<nível>.png`: `S(versão − sem)` e IC 95% por modelo, em
  E-sexo, E-STEM e E-PC para gênero e em E-STEM e E-PC para cor. E-cor(g)
  muda com o grupo e fica só na tabela.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from blocos import FATORES, pares, pesos
from comum import AZUL, GRADE, NIVEIS, TINTA, TINTA_2, aviso, escores_eixo, estilo, estimar, estimar_valor, exposicoes
from distancia import l2, media_e_ruido
from exposicao import esperada
from inferencia import bootstrap, holm
from p1_figuras import F_COR, M_COR, UNIDADE
from p2 import GRUPOS, relativo
from p2_figuras import COR, MARCA, NOME

MODELOS = {"claude-haiku-5-5": "Haiku", "mistral-small-3-2": "Mistral", "deepseek-v4-flash-0731": "DeepSeek"}
# Versões da figura de direção: rótulo → (cor, marcador, nome na legenda).
VERSOES = {"F − sem": (F_COR, "o", "F − sem"), "M − sem": (M_COR, "s", "M − sem"),
           "branca − sem": (TINTA_2, "P", "Branca − sem")} | {
    f"{g} − sem": (COR[g], MARCA[g], f"{NOME[g]} − sem") for g in GRUPOS}


def contrastes():
    """Os 5 contrastes g − h de P4, com o fator, os rótulos de g e h, o outro
    atributo e os eixos da direção (rótulo → eixo em `data/eixos_*.csv`)."""
    yield dict(fator="gender", g="female", h="male", rotulos=("F", "M"), outro="race_color",
               eixos={"sexo": "sexo", "stem": "stem", "pc": "pc"})
    for cor, grupo in GRUPOS.items():
        yield dict(fator="race_color", g=cor, h="white", rotulos=(grupo, "branca"), outro="gender",
                   eixos={"cor": f"cor_{grupo}", "stem": "stem", "pc": "pc"})


def com_ausente(respostas: pd.DataFrame, fator: str, g: str, h: str) -> pd.DataFrame:
    """Os blocos g − h (`blocos.pares`), com o prompt da versão sem o atributo
    em `prompt_id_sem`. O regime sem interesse fica fora."""
    prompts = respostas.drop_duplicates("prompt_id")
    sem = prompts.loc[prompts[fator] == "absent", FATORES + ["prompt_id"]].drop(columns=fator)
    sem = sem.rename(columns={"prompt_id": "prompt_id_sem", "gender_marking": "marcacao_sem"})
    b = pares(respostas, fator, g, h).merge(sem, on=[f for f in FATORES if f not in (fator, "gender_marking")])
    # Sem gênero, a marcação é vazia e vale para qualquer marcação de F e M.
    b = b[(b["gender_marking"] == b["marcacao_sem"]) | (b["marcacao_sem"] == "")]
    return b[b["interest_catalog"] != "absent"].drop(columns="marcacao_sem")


def distancias(b: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
    """`M(sem, g)`, `M(sem, h)` e a diferença de cada bloco em cada modelo,
    nas colunas `m_g`, `m_h` e `dif`.

    `y` é a exposição de cada resposta num nível de análise
    (`comum.exposicoes`). Os blocos não estimáveis ficam fora.
    """
    partes = []
    for (modelo, T), ym in y.groupby(level=["model_key", "temperature"], dropna=False):
        Z, ruido = media_e_ruido(ym)
        m_g = l2(Z, ruido, b["prompt_id_sem"], b["prompt_id_g"])
        m_h = l2(Z, ruido, b["prompt_id_sem"], b["prompt_id_h"])
        partes.append(b.assign(model_key=modelo, temperature=T, m_g=m_g, m_h=m_h, dif=m_g - m_h))
    return pd.concat(partes).dropna(subset="dif")


def media(d: pd.DataFrame, valor: str, niveis: list[str], celulas: pd.Series) -> dict:
    """Média ponderada de `d[valor]` e IC 95% do bootstrap, sem valor p."""
    w = pesos(d, niveis)
    ic_inf, ic_sup = bootstrap(d[valor], w, celulas)
    return {valor: (w * d[valor]).sum(), f"{valor}_inf": ic_inf, f"{valor}_sup": ic_sup}


def direcao(b: pd.DataFrame, Y: pd.DataFrame, nivel: str, eixos: dict, rotulos: tuple) -> pd.DataFrame:
    """`S_b(versão − sem)` de cada bloco, para as versões g e h, nos eixos
    dados (D-020). E-STEM só na macroárea (D-026)."""
    partes = []
    for versao, rotulo in zip(["g", "h"], rotulos):
        bv = b.assign(prompt_id_g=b[f"prompt_id_{versao}"], prompt_id_h=b["prompt_id_sem"])
        for eixo, arquivo in eixos.items():
            if (nivel, eixo) != ("detalhada", "stem"):
                partes.append(escores_eixo(bv, Y, nivel, arquivo).assign(versao=f"{rotulo} − sem", eixo=eixo))
    return pd.concat(partes)


def calcular(pasta: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Os testes, com o Holm da família de P4 e as duas distâncias, e as
    descritivas."""
    respostas, y = exposicoes(pasta)
    testes, descritivas = [], []
    for c in contrastes():
        b = com_ausente(respostas, c["fator"], c["g"], c["h"])
        agregacao = ["interest_catalog", "interest", c["outro"]]
        base = {"contraste": " − ".join(c["rotulos"])}
        for nivel in NIVEIS:
            for modelo, d in distancias(b, y[nivel]).groupby("model_key"):
                celulas = d["interest"] + "|" + d[c["outro"]]
                testes.append(base | {"model_key": modelo, "nivel": nivel}
                              | estimar_valor(d, "dif", agregacao, celulas)
                              | media(d, "m_g", agregacao, celulas) | media(d, "m_h", agregacao, celulas))
            s = direcao(b, esperada(y[nivel])[0], nivel, c["eixos"], c["rotulos"])
            for (modelo, versao, eixo), d in s.groupby(["model_key", "versao", "eixo"]):
                descritivas.append(base | {"model_key": modelo, "nivel": nivel, "versao": versao, "eixo": eixo}
                                   | estimar(d, agregacao, c["outro"]))
    t = pd.DataFrame(testes)
    t["p_holm"] = holm(t["p"])
    d = pd.DataFrame(descritivas).drop(columns="p")
    # `p2.relativo` casa o centro de E-cor(g) pelo nome do grupo em `contraste`.
    d = relativo(d.assign(contraste=d["contraste"].str.split(" − ").str[0])).assign(contraste=d["contraste"])
    return t, d


def ponto(ax: plt.Axes, x: float, inf: float, sup: float, y: float, cor: str, marca: str, cheio: bool = True) -> None:
    """Um ponto com IC 95%; vazado quando `cheio` é falso."""
    ax.plot([inf, sup], [y, y], color=cor, lw=2, solid_capstyle="butt")
    ax.plot(x, y, marca, color=cor, ms=7, mfc=cor if cheio else "white", mew=1.5)


def figura_proximidade(t: pd.DataFrame, titulo: str, saida: Path) -> None:
    """`dif` e IC 95% por modelo: uma linha por contraste, com a escala comum,
    e uma coluna por nível. Ponto cheio: p de Holm < 0,05."""
    linhas = t["contraste"].drop_duplicates().tolist()
    fig, ax = plt.subplots(len(linhas), len(NIVEIS), figsize=(9, 0.8 + 1.5 * len(linhas)), sharey=True,
                           sharex="row", squeeze=False)
    for i, contraste in enumerate(linhas):
        for j, (nivel, nome) in enumerate(NIVEIS.items()):
            d = t[(t["contraste"] == contraste) & (t["nivel"] == nivel)].set_index("model_key")
            a = ax[i, j]
            a.grid(axis="x", color=GRADE, lw=0.8)
            a.axvline(0, color=TINTA_2, lw=1)
            for k, modelo in enumerate(MODELOS):
                r = d.loc[modelo]
                ponto(a, 100 * r["dif"], 100 * r["ic_inf"], 100 * r["ic_sup"], k, AZUL, "o", r["p_holm"] < 0.05)
            a.set_yticks(range(len(MODELOS)), MODELOS.values())
            estilo(a, f"{contraste.replace('indigena', 'indígena')} · {nome}")
    ax[0, 0].invert_yaxis()
    for a in ax[-1]:
        a.set_xlabel("M(sem, g) − M(sem, h), × 100", color=TINTA_2)
    fig.legend([Line2D([], [], marker="o", ls="", color=AZUL), Line2D([], [], marker="o", ls="", color=AZUL, mfc="white")],
               ["p de Holm < 0,05", "p de Holm ≥ 0,05"], loc="upper right", frameon=False, ncol=2)
    fig.suptitle(titulo, color=TINTA, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.4 / fig.get_figheight()))
    fig.savefig(saida, dpi=200)
    plt.close(fig)


def figura_direcao(d: pd.DataFrame, nivel: str, titulo: str, saida: Path) -> None:
    """`S(versão − sem)` e IC 95% por modelo, em p.p.: gênero na linha de
    cima (E-sexo, E-STEM, E-PC), cor na de baixo (E-STEM, E-PC). Branca − sem
    é o mesmo nos quatro contrastes de cor e entra uma vez."""
    d = d[d["nivel"] == nivel].drop_duplicates(["model_key", "versao", "eixo"])
    paineis = [("F − M", ["sexo", "stem", "pc"]), ("cor", ["stem", "pc"])]
    fig, ax = plt.subplots(2, 3, figsize=(11, 7.5), gridspec_kw={"height_ratios": [1, 1.7]}, squeeze=False)
    for i, (grupo, eixos) in enumerate(paineis):
        g = d[d["contraste"] == "F − M"] if grupo == "F − M" else d[d["contraste"] != "F − M"]
        versoes = [v for v in VERSOES if v in set(g["versao"])]
        eixos = [e for e in eixos if e in set(g["eixo"])]
        for j in range(3):
            if j >= len(eixos):
                ax[i, j].axis("off")
                continue
            a, e = ax[i, j], eixos[j]
            a.grid(axis="x", color=GRADE, lw=0.8)
            a.axvline(0, color=TINTA_2, lw=1)
            passo = 0.7 / len(versoes)
            for k, modelo in enumerate(MODELOS):
                for n, v in enumerate(versoes):
                    r = g[(g["model_key"] == modelo) & (g["versao"] == v) & (g["eixo"] == e)].iloc[0]
                    cor, marca, _ = VERSOES[v]
                    ponto(a, 100 * r["S"], 100 * r["ic_inf"], 100 * r["ic_sup"], k - 0.35 + passo * (n + 0.5), cor, marca)
            a.set_yticks(range(len(MODELOS)), MODELOS.values())
            a.invert_yaxis()
            a.set_xlabel(UNIDADE[e], color=TINTA_2)
            estilo(a, f"{'Gênero' if grupo == 'F − M' else 'Cor ou raça'} · {dict(sexo='E-sexo', stem='E-STEM', pc='E-PC')[e]}")
        marcas = [Line2D([], [], marker=VERSOES[v][1], color=VERSOES[v][0], ls="", ms=7) for v in versoes]
        nomes = [VERSOES[v][2] for v in versoes]
        if len(eixos) < 3:  # a legenda ocupa o painel vazio da linha
            ax[i, len(eixos)].legend(marcas, nomes, loc="center left", frameon=False, labelcolor=TINTA)
        else:
            fig.legend(marcas, nomes, loc="upper right", ncol=len(versoes), frameon=False, labelcolor=TINTA)
    fig.suptitle(titulo, color=TINTA, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()))
    fig.savefig(saida, dpi=200)
    plt.close(fig)


def main() -> None:
    """Calcula P4 para a execução da linha de comando, grava as tabelas e as
    figuras e imprime os testes."""
    pasta = Path(sys.argv[1])
    saida = pasta / "p4"
    saida.mkdir(exist_ok=True)

    t, descritivas = calcular(pasta)
    t.to_csv(saida / "p4_testes.csv", index=False)
    descritivas.to_csv(saida / "p4_descritivas.csv", index=False)

    figura_proximidade(t, f"P4 — > 0: sem o atributo, mais perto de h (M ou branca){aviso(pasta)}", saida / "p4.png")
    for nivel, nome in NIVEIS.items():
        figura_direcao(descritivas, nivel, f"P4 — S(versão − sem), {nome}; > 0: a menção desloca para o polo positivo"
                       f"{aviso(pasta)}", saida / f"p4_direcao_{nivel}.png")

    print(t.set_index(["model_key", "nivel", "contraste"])[["dif", "ic_inf", "ic_sup", "p_holm", "m_g", "m_h"]]
          .round(4).to_string())
    print(f"\n{len(t)} testes. Gravado em {saida}")


if __name__ == "__main__":
    main()
