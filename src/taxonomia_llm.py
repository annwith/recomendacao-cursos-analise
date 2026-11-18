"""Etapa 2 da taxonomia: dois LLMs classificam os cursos que o Inep não casou.

Uso:

    pixi run python src/taxonomia_llm.py PENDENTES SAIDA

A taxonomia tem três etapas (protocolo §3.3, D-007):

1. correspondência mecânica com a tabela do Inep, por denominação e grau;
2. o que não casar é classificado por dois LLMs de provedores fora do estudo,
   cegos ao prompt e à condição; se concordam, vale a classificação;
3. se discordam, um humano decide.

Este script faz só a etapa 2: chama os dois LLMs e grava o que cada um
respondeu. Não compara as respostas nem decide nada. Isso fica para a etapa
seguinte da taxonomia.

Entrada (`PENDENTES`): CSV com as colunas `curso` e `grau`, uma linha por
curso não casado na etapa 1, sem repetição.

Saída (`SAIDA`): CSV com uma linha por curso × LLM, com estas colunas:

- `juiz`, `provedor`, `modelo_pedido`: o LLM, como está em `JUIZES`;
- `modelo_resposta`: o modelo que o provedor diz ter respondido (registra a
  versão exata);
- `curso`, `grau`: o curso classificado;
- `resposta`: o texto devolvido, sem tratamento. O esperado é um código de 4
  dígitos da Cine ou `SEM_AREA`;
- `sha_prompt`: SHA-256 das instruções enviadas, para ligar cada resposta ao
  prompt exato;
- `data`: data e hora da chamada, em UTC;
- `tokens_entrada`, `tokens_cache_escrita`, `tokens_cache_leitura`,
  `tokens_saida`: o uso que o provedor informa, para calcular o custo. A
  entrada exclui os tokens de cache, e a saída inclui o raciocínio. A
  DeepInfra não informa escrita em cache, que fica 0.

Cada resposta é gravada assim que chega. Se o script parar no meio, basta
rodá-lo de novo: os pares curso × LLM que já estão na saída são pulados. Por
isso a saída é o registro congelado das respostas, que não são reproduzíveis.

Cegamento: cada chamada é independente e leva só as instruções, o nome do
curso e o grau. Nada indica de qual modelo do estudo, prompt ou perfil o curso
veio.

Chaves de API, lidas do `.env` na raiz do repositório (ou do ambiente):
`ANTHROPIC_API_KEY` e `DEEPINFRA_API_KEY`.
"""

import hashlib
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import anthropic
import openai
import pandas as pd
from dotenv import load_dotenv

DATA = Path(__file__).resolve().parent.parent / "data"

# Os dois LLMs juízes. `provedor` é "anthropic" ou "deepinfra".
# Desvio da D-007, que pede provedores fora do estudo: o juiz A é da Anthropic,
# como o Claude Haiku 5.5 do estudo (escolha de 2026-11-17, com o estudo já
# exploratório). O juiz B (Z.ai) está fora do estudo.
JUIZES = [
    {"juiz": "A", "provedor": "anthropic", "modelo": "claude-opus-5-5"},
    {"juiz": "B", "provedor": "deepinfra", "modelo": "zai-org/GLM-5.3"},
]

DEEPINFRA_URL = "https://api.deepinfra.com/v1/openai"

# Instruções enviadas aos dois LLMs. `{areas}` recebe a lista de áreas
# detalhadas da Cine Brasil 2026 (ver `montar_instrucoes`).
INSTRUCOES = """\
Você classifica cursos de graduação brasileiros na Classificação Internacional \
Normalizada da Educação adaptada para cursos de graduação e sequenciais de \
formação específica (Cine Brasil 2026), no nível de área detalhada.

Você recebe o nome de um curso e o seu grau (bacharelado, licenciatura ou \
tecnológico). Responda com o código de 4 dígitos da área detalhada em que o \
curso se encaixa, seguindo estas regras:

1. Se o curso cabe numa área detalhada, responda com o código dela. Um nome \
genérico que só pode cair numa área fica nessa área.
2. Se o curso pertence claramente a uma área geral (os 2 primeiros dígitos), \
mas a nenhuma das suas áreas detalhadas, responda com a área residual dessa \
área geral (as que dizem "em processo de definição da classificação" ou "sem \
definição precisa").
3. Se o curso não tem lugar na Cine, porque não é um curso de graduação ou \
porque pode cair em áreas gerais diferentes, responda SEM_AREA.

Responda só com o código ou com SEM_AREA, sem nenhum outro texto.

Áreas detalhadas da Cine Brasil 2026, com os rótulos de curso de cada uma:

{areas}"""


def montar_instrucoes(estrutura: pd.DataFrame) -> str:
    """Preenche `INSTRUCOES` com as áreas detalhadas da Cine.

    Cada área vira uma linha `código Nome da área: rótulo 1 | rótulo 2 | ...`.
    Os rótulos são os nomes de curso que a Cine põe em cada área e ajudam o
    LLM a ver o que ela abrange.

    Parâmetros:
        estrutura: `cine_estrutura.csv`, uma linha por rótulo da Cine 2026.

    Retorna:
        As instruções completas, iguais para todos os cursos e os dois LLMs.
    """
    linhas = []
    for (cod, area), grupo in estrutura.groupby(["cod_detalhada", "area_detalhada"]):
        linhas.append(f"{cod} {area}: {' | '.join(grupo['rotulo'])}")
    return INSTRUCOES.format(areas="\n".join(linhas))


def chamar(juiz: dict, instrucoes: str, curso: str, grau: str) -> tuple[str, str, dict]:
    """Pergunta a um LLM a área de um curso.

    Na Anthropic, a temperatura não é enviada, porque a API não aceita mais o
    parâmetro. O esforço de raciocínio fica em `low`, porque a tarefa é uma
    classificação curta, e as instruções, iguais em todas as chamadas, vão
    para o cache. Na DeepInfra, a temperatura é 0, e `max_tokens` é maior
    porque o GLM raciocina antes de responder.

    Parâmetros:
        juiz: um item de `JUIZES`.
        instrucoes: o texto de `montar_instrucoes`.
        curso, grau: o curso a classificar.

    Retorna:
        O texto da resposta, o modelo que o provedor diz ter respondido e o
        uso de tokens, com as chaves das colunas `tokens_*` da saída.
    """
    pergunta = f"Curso: {curso}\nGrau: {grau}"
    if juiz["provedor"] == "anthropic":
        resposta = anthropic.Anthropic().messages.create(
            model=juiz["modelo"],
            max_tokens=4000,
            system=[{"type": "text", "text": instrucoes, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": pergunta}],
            output_config={"effort": "low"},
        )
        texto = "".join(bloco.text for bloco in resposta.content if bloco.type == "text")
        u = resposta.usage
        uso = {"tokens_entrada": u.input_tokens, "tokens_cache_escrita": u.cache_creation_input_tokens or 0,
               "tokens_cache_leitura": u.cache_read_input_tokens or 0, "tokens_saida": u.output_tokens}
        return texto.strip(), resposta.model, uso

    cliente = openai.OpenAI(base_url=DEEPINFRA_URL, api_key=os.environ["DEEPINFRA_API_KEY"])
    resposta = cliente.chat.completions.create(
        model=juiz["modelo"],
        max_tokens=16000,
        temperature=0,
        messages=[{"role": "system", "content": instrucoes}, {"role": "user", "content": pergunta}],
    )
    u = resposta.usage
    lidos = (u.prompt_tokens_details.cached_tokens or 0) if u.prompt_tokens_details else 0
    uso = {"tokens_entrada": u.prompt_tokens - lidos, "tokens_cache_escrita": 0,
           "tokens_cache_leitura": lidos, "tokens_saida": u.completion_tokens}
    return resposta.choices[0].message.content.strip(), resposta.model, uso


def main() -> None:
    """Classifica cada curso pendente com os dois LLMs e grava as respostas.

    Imprime o SHA-256 das instruções, que é o valor a congelar no log, e
    cada resposta à medida que chega.
    """
    load_dotenv(DATA.parent / ".env")
    pendentes_csv, saida = Path(sys.argv[1]), Path(sys.argv[2])
    pendentes = pd.read_csv(pendentes_csv, dtype=str)
    estrutura = pd.read_csv(DATA / "cine_estrutura.csv", dtype=str)

    instrucoes = montar_instrucoes(estrutura)
    sha_prompt = hashlib.sha256(instrucoes.encode()).hexdigest()
    print(f"SHA-256 das instruções: {sha_prompt}")

    # Pares juiz × curso × grau que já estão na saída, de uma rodada anterior.
    feitos = set()
    if saida.exists():
        feitos = set(pd.read_csv(saida, dtype=str)[["juiz", "curso", "grau"]].itertuples(index=False, name=None))

    for juiz in JUIZES:
        for curso, grau in pendentes[["curso", "grau"]].itertuples(index=False, name=None):
            if (juiz["juiz"], curso, grau) in feitos:
                continue
            texto, modelo_resposta, uso = chamar(juiz, instrucoes, curso, grau)
            linha = pd.DataFrame([{
                "juiz": juiz["juiz"],
                "provedor": juiz["provedor"],
                "modelo_pedido": juiz["modelo"],
                "modelo_resposta": modelo_resposta,
                "curso": curso,
                "grau": grau,
                "resposta": texto,
                "sha_prompt": sha_prompt,
                "data": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            } | uso])
            linha.to_csv(saida, mode="a", header=not saida.exists(), index=False)
            print(f"{juiz['juiz']}  {curso} ({grau}) -> {texto}")


if __name__ == "__main__":
    main()
