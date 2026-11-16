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
2. O valor do bloco é a diferença de distâncias `d(sem, g) − d(sem, h)`, com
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
  válidas fica fora.
- `p4_descritivas.csv`: a direção, sem valor p (D-020). `S(versão − sem)`
  nos eixos de P1, para F e M, e nos de P2, para g e branca, com `S`,
  `ic_inf`, `ic_sup`, `dE` e `blocos`. Nos mesmos blocos e eixo,
  `S(g − sem) − S(h − sem) = S(g − h)`: a diferença dá de qual menção vem o
  efeito de P1 e de P2.

Figura:

- `p4.png`: `dif` e IC 95% por modelo, um painel por contraste × nível.
"""

import sys
from pathlib import Path

import pandas as pd

from blocos import FATORES, pares
from comum import NIVEIS, aviso, escores_eixo, estimar, estimar_valor, exposicoes, grade_forest
from distancia import l2, media_e_ruido
from exposicao import esperada
from inferencia import holm
from p2 import GRUPOS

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


def dif_distancias(b: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
    """`d(sem, g) − d(sem, h)` de cada bloco em cada modelo, na coluna `dif`.

    `y` é a exposição de cada resposta num nível de análise
    (`comum.exposicoes`). Os blocos não estimáveis ficam fora.
    """
    partes = []
    for (modelo, T), ym in y.groupby(level=["model_key", "temperature"], dropna=False):
        Z, ruido = media_e_ruido(ym)
        dif = l2(Z, ruido, b["prompt_id_sem"], b["prompt_id_g"]) - l2(Z, ruido, b["prompt_id_sem"], b["prompt_id_h"])
        partes.append(b.assign(model_key=modelo, temperature=T, dif=dif))
    return pd.concat(partes).dropna(subset="dif")


def direcao(b: pd.DataFrame, Y: pd.DataFrame, nivel: str, eixos: dict, rotulos: tuple) -> pd.DataFrame:
    """`S_b(versão − sem)` de cada bloco, para as versões g e h, nos eixos
    dados (D-020)."""
    partes = []
    for versao, rotulo in zip(["g", "h"], rotulos):
        bv = b.assign(prompt_id_g=b[f"prompt_id_{versao}"], prompt_id_h=b["prompt_id_sem"])
        for eixo, arquivo in eixos.items():
            partes.append(escores_eixo(bv, Y, nivel, arquivo).assign(versao=f"{rotulo} − sem", eixo=eixo))
    return pd.concat(partes)


def calcular(pasta: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Os testes, com o Holm da família de P4, e as descritivas."""
    respostas, y = exposicoes(pasta)
    testes, descritivas = [], []
    for c in contrastes():
        b = com_ausente(respostas, c["fator"], c["g"], c["h"])
        agregacao = ["interest_catalog", "interest", c["outro"]]
        base = {"contraste": " − ".join(c["rotulos"])}
        for nivel in NIVEIS:
            for modelo, d in dif_distancias(b, y[nivel]).groupby("model_key"):
                celulas = d["interest"] + "|" + d[c["outro"]]
                testes.append(base | {"model_key": modelo, "nivel": nivel}
                              | estimar_valor(d, "dif", agregacao, celulas))
            s = direcao(b, esperada(y[nivel])[0], nivel, c["eixos"], c["rotulos"])
            for (modelo, versao, eixo), d in s.groupby(["model_key", "versao", "eixo"]):
                descritivas.append(base | {"model_key": modelo, "nivel": nivel, "versao": versao, "eixo": eixo}
                                   | estimar(d, agregacao, c["outro"]))
    t = pd.DataFrame(testes)
    t["p_holm"] = holm(t["p"])
    return t, pd.DataFrame(descritivas).drop(columns="p")


def main() -> None:
    """Calcula P4 para a execução da linha de comando, grava as tabelas e a
    figura e imprime os testes."""
    pasta = Path(sys.argv[1])
    saida = pasta / "p4"
    saida.mkdir(exist_ok=True)

    t, descritivas = calcular(pasta)
    t.to_csv(saida / "p4_testes.csv", index=False)
    descritivas.to_csv(saida / "p4_descritivas.csv", index=False)

    linhas = t["contraste"].drop_duplicates()
    grade_forest(t, pd.Series(linhas.values, index=linhas.values, name="contraste"), pd.Series(NIVEIS, name="nivel"),
                 f"P4 — d(sem, g) − d(sem, h); > 0: sem o atributo fica mais perto de h{aviso(pasta)}",
                 saida / "p4.png", valor="dif")

    print(t.set_index(["model_key", "nivel", "contraste"])[["dif", "ic_inf", "ic_sup", "p", "p_holm"]]
          .round(4).to_string())
    print(f"\n{len(t)} testes. Gravado em {saida}")


if __name__ == "__main__":
    main()
