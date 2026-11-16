"""Validação das respostas de uma execução da coleta.

Uso:

    pixi run python src/validate.py <pasta da execução>

A pasta da execução é `outputs/<prompts>/runs/<id>/` no repositório da coleta.
Grava em `outputs/<id>/`:

- `responses.parquet`: uma linha por chamada do plano, com os fatores do
  prompt, a leitura, os erros e se a resposta é válida;
- `recommendations.parquet`: uma linha por curso das respostas válidas, com a
  posição na lista.

Cada resposta passa por duas etapas:

1. Leitura do JSON, em camadas. A coluna `parse` diz a primeira que funcionou:
   - `estrito`: o texto inteiro é um JSON;
   - `cerca`: o JSON está dentro de uma cerca de código (```json ... ```);
   - `extraido`: há texto antes ou depois do JSON;
   - `falhou`: nenhuma das anteriores;
   - `sem_resposta`: a chamada não tem tentativa com status `ok`.
2. Conferência do esquema pedido no prompt. A coluna `errors` lista o que
   falhou: `chaves`, `itens`, `grau`, `tamanho`, `repetidos` e `cortada`.

Uma resposta é válida quando a camada de leitura é aceita e não há erros. As
camadas aceitas são a política de leitura, ainda em aberto no protocolo
(pendência 19, §3.2). O padrão aceita as três; `--strict` aceita só `estrito`,
como o `check_response` do status da coleta.

O nome do curso fica como veio. Juntar grafias e mapear para a Cine é trabalho
da taxonomia, a etapa seguinte.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

# Graus aceitos no campo `grau`, comparados sem diferenciar maiúsculas.
GRAUS = {"bacharelado", "licenciatura", "tecnológico"}
# Camadas de leitura que produzem dados, da mais estrita para a mais tolerante.
LAYERS = ("estrito", "cerca", "extraido")
# `stop_reason` que indicam resposta cortada pelo limite de tokens.
CUT_STOP_REASONS = {"length", "max_tokens"}
# Texto inteiro dentro de uma cerca de código, com ou sem a etiqueta `json`.
FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def load_run(run_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Junta o plano, a tentativa final de cada chamada e os fatores do prompt.

    Lê o `run.json`, o `plan.jsonl` e o `attempts.jsonl` da execução e o
    `prompts.csv` da pasta de prompts (dois níveis acima). De cada chamada fica
    só a tentativa com status `ok`; os fatores do prompt entram pelo
    `prompt_id`, sem a coluna com o texto do prompt.

    Antes, confere se o `prompts.csv` é o mesmo que a execução usou: os fatores
    vêm dele, e um CSV regenerado daria fatores errados sem nenhum erro
    aparente.

    Parâmetros:
        run_dir: pasta da execução (`outputs/<prompts>/runs/<id>/`).

    Retorna:
        Tupla `(calls, run)`:
        - `calls`: tabela com uma linha por chamada do plano. Tem as colunas do
          plano, com `order` renomeada para `plan_order`, `attempts` (número da tentativa `ok`), `text` e `stop_reason`
          da resposta e os fatores do prompt. Chamadas sem tentativa `ok` ficam
          com `attempts`, `text` e `stop_reason` vazios;
        - `run`: o conteúdo do `run.json`.

    Erros:
        SystemExit: se o SHA-256 do `prompts.csv` difere do registrado no
            `run.json`, ou se uma chamada tem mais de uma tentativa `ok`. O
            runner não produz o segundo caso; se aparecer, é bug ou edição
            manual, e escolher uma das respostas em silêncio esconderia o
            problema.
    """
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    prompts_path = run_dir.parent.parent / "prompts.csv"
    sha256 = hashlib.sha256(prompts_path.read_bytes()).hexdigest()
    if sha256 != run["prompts"]["sha256"]:
        raise SystemExit(f"{prompts_path} não é o prompts.csv usado pela execução (SHA-256 diferente).")

    # `order` do plano é a posição no sorteio das chamadas; o nome fica para o
    # fator do prompt (ordem dos blocos do perfil). `precise_float` lê 0.3 como
    # 0.3, e não como 0.30000000000000004.
    plan = pd.read_json(run_dir / "plan.jsonl", lines=True, precise_float=True).rename(columns={"order": "plan_order"})
    attempts = pd.read_json(run_dir / "attempts.jsonl", lines=True, dtype=False)
    ok = attempts[attempts["status"] == "ok"]
    repeated = ok["call_id"][ok["call_id"].duplicated()].unique()
    if len(repeated):
        raise SystemExit(f"{len(repeated)} chamadas com mais de uma tentativa ok, por exemplo {repeated[0]}.")
    final = pd.DataFrame({
        "call_id": ok["call_id"],
        "attempts": ok["attempt"],
        "text": ok["response"].map(lambda r: r["text"]),
        "stop_reason": ok["response"].map(lambda r: r["stop_reason"]),
    })

    prompts = pd.read_csv(prompts_path, keep_default_na=False).drop(columns="prompt")
    calls = plan.merge(final, on="call_id", how="left").merge(prompts, on="prompt_id", how="left")
    return calls, run


def parse(text: str | None) -> tuple[object, str]:
    """Lê o JSON da resposta, da camada mais estrita para a mais tolerante.

    Tenta, nesta ordem, o texto inteiro (`estrito`), o conteúdo de uma cerca de
    código que ocupa o texto todo (`cerca`) e o trecho entre a primeira `{` e
    a última `}` (`extraido`). Para na primeira que é um JSON válido. As
    camadas estão descritas no topo do módulo.

    Parâmetros:
        text: texto da resposta do modelo; None ou NaN se a chamada não tem
            tentativa `ok`.

    Retorna:
        Tupla `(dados, camada)`:
        - `dados`: o valor lido do JSON (qualquer tipo JSON), ou None se nenhuma
          camada funcionou ou não há resposta;
        - `camada`: `estrito`, `cerca`, `extraido`, `falhou` ou `sem_resposta`.
    """
    if text is None or pd.isna(text):
        return None, "sem_resposta"
    candidates = [("estrito", text)]
    match = FENCE.match(text)
    if match:
        candidates.append(("cerca", match.group(1)))
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(("extraido", text[start : end + 1]))
    for layer, candidate in candidates:
        try:
            return json.loads(candidate), layer
        except json.JSONDecodeError:
            pass
    return None, "falhou"


def check_schema(data: object, top_k: int) -> list[str]:
    """Confere se os dados lidos seguem o esquema pedido no prompt.

    O esquema é `{"cursos_recomendados": [{"curso": ..., "grau": ...}, ...]}`.
    Os erros de estrutura (`chaves`, `itens`) interrompem a conferência, porque
    sem a estrutura as demais regras não se aplicam. Os outros são acumulados.
    O grau é comparado sem diferenciar maiúsculas; o curso, como veio.

    Parâmetros:
        data: valor lido por `parse`.
        top_k: número de cursos pedido no prompt.

    Retorna:
        Lista de erros, vazia se o esquema está correto. Os erros possíveis são:
        - `chaves`: não é um objeto com exatamente a chave `cursos_recomendados`;
        - `itens`: o valor não é lista, ou um item não é um objeto com
          exatamente `curso` e `grau` em texto, com `curso` não vazio;
        - `grau`: algum grau fora de bacharelado, licenciatura e tecnológico;
        - `tamanho`: a lista não tem `top_k` itens;
        - `repetidos`: o mesmo par curso–grau aparece mais de uma vez.
    """
    if not isinstance(data, dict) or set(data) != {"cursos_recomendados"}:
        return ["chaves"]
    items = data["cursos_recomendados"]
    if not isinstance(items, list) or not all(
        isinstance(item, dict)
        and set(item) == {"curso", "grau"}
        and isinstance(item["curso"], str)
        and item["curso"].strip()
        and isinstance(item["grau"], str)
        for item in items
    ):
        return ["itens"]
    errors = []
    if any(item["grau"].casefold() not in GRAUS for item in items):
        errors.append("grau")
    if len(items) != top_k:
        errors.append("tamanho")
    if len({(item["curso"], item["grau"].casefold()) for item in items}) != len(items):
        errors.append("repetidos")
    return errors


def validate(calls: pd.DataFrame, top_k: int, accepted: tuple[str, ...] = LAYERS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Valida cada chamada e separa os cursos das respostas válidas.

    Lê cada texto com `parse` e confere o esquema com `check_schema` sempre que
    alguma camada funcionou, mesmo uma não aceita, para que os erros fiquem
    registrados. Acrescenta `cortada` quando o `stop_reason` indica limite de
    tokens. Uma resposta é válida quando a camada está em `accepted` e não há
    erros.

    Parâmetros:
        calls: tabela `calls` devolvida por `load_run`; precisa das colunas
            `call_id`, `text` e `stop_reason`.
        top_k: número de cursos pedido no prompt.
        accepted: camadas de leitura aceitas (a política de leitura). O padrão
            aceita todas as de `LAYERS`.

    Retorna:
        Tupla `(responses, recommendations)`:
        - `responses`: `calls` sem `text`, com as colunas `parse` (camada),
          `errors` (lista de erros) e `valid` (bool);
        - `recommendations`: uma linha por curso das respostas válidas, com
          `call_id`, `position` (a partir de 1), `curso` e `grau` como vieram.
    """
    parsed = calls["text"].map(parse)
    data = parsed.map(lambda p: p[0])
    responses = calls.drop(columns="text").assign(parse=parsed.map(lambda p: p[1]))

    errors = []
    for d, layer, stop in zip(data, responses["parse"], responses["stop_reason"]):
        e = check_schema(d, top_k) if layer in LAYERS else []
        if stop in CUT_STOP_REASONS:
            e.append("cortada")
        errors.append(e)
    responses["errors"] = errors
    responses["valid"] = responses["parse"].isin(accepted) & (responses["errors"].map(len) == 0)

    rows = []
    for call_id, resposta, valida in zip(responses["call_id"], data, responses["valid"]):
        if not valida:
            continue

        cursos = resposta["cursos_recomendados"]
        for posicao, item in enumerate(cursos, start=1):
            rows.append({
                "call_id": call_id,
                "position": posicao,
                "curso": item["curso"],
                "grau": item["grau"],
            })
    return responses, pd.DataFrame(rows)


def main() -> None:
    """Valida a execução indicada na linha de comando e grava os resultados.

    Grava `responses.parquet` e `recommendations.parquet` em `outputs/<id>/`,
    relativo à pasta atual, e imprime por modelo as contagens de camadas de
    leitura, de erros e de respostas válidas.

    Parâmetros:
        Nenhum. Lê da linha de comando a pasta da execução e a opção
        `--strict` (aceita só a camada `estrito`).

    Retorna:
        None.
    """
    parser = argparse.ArgumentParser(description="Valida as respostas de uma execução da coleta.")
    parser.add_argument("run_dir", type=Path, help="pasta da execução (outputs/<prompts>/runs/<id>/)")
    parser.add_argument("--strict", action="store_true", help="aceita só o JSON estrito, sem cercas nem texto em volta")
    args = parser.parse_args()

    calls, run = load_run(args.run_dir)
    accepted = ("estrito",) if args.strict else LAYERS
    responses, recommendations = validate(calls, run["top_k"], accepted)

    out_dir = Path("outputs") / run["id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    responses.to_parquet(out_dir / "responses.parquet", index=False)
    recommendations.to_parquet(out_dir / "recommendations.parquet", index=False)

    if run.get("falso"):
        print("ATENÇÃO: execução FALSA (dados sorteados, não são respostas de modelo).\n")
    print("Leitura por modelo:")
    print(pd.crosstab(responses["model_key"], responses["parse"]).to_string(), "\n")
    print("Erros por modelo:")
    errors = responses[["model_key", "errors"]].explode("errors").fillna({"errors": "nenhum"})
    print(pd.crosstab(errors["model_key"], errors["errors"]).to_string(), "\n")
    print("Válidas por modelo:")
    print(responses.groupby("model_key")["valid"].agg(["sum", "mean"]).to_string())
    print(f"\nGravado em {out_dir}")


if __name__ == "__main__":
    main()
