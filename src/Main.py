from .Parcer import Error, Parser
from .llm_sdk import Small_LLM_Model as llm
from typing import Any
from .Gen_model import (generate_args_with_retry,
                        generate_func_name,
                        extra_semantic_heuristic,
                        normalize_args,
                        )
from .Validate import validate_func_name, validate_args
import os
import json
import sys


"Questa funzione salva i dati in JSON in modo"
"atomico per evitare file parziali o corrotti in"
"caso di crash: ricava il percorso assoluto, crea"
"la cartella di destinazione se manca e apre un file"
"temporaneo nella stessa cartella includendo il PID del"
"processo per evitare conflitti paralleli. Scrive il JSON"
"in UTF-8, svuota i buffer con flush e os.fsync, sostituisce"
"il file finale con os.replace e nel blocco finally elimina"
"l'eventuale file temporaneo residuo."


def write_json_atomically(output_file: str, data: list[Any]) -> None:
    output_path = os.path.abspath(output_file)
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)
    temp_path = f"{output_path}.{os.getpid()}.tmp"
    try:
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, output_path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def main() -> None:
    try:
        parce = Parser()
        model = llm()
        prompt, function = parce.parce()
        updated_prompts: list[dict[str, Any]] = []
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_dir = os.path.dirname(script_dir)
        output_dir = os.path.join(project_dir, "data", "output")
        os.makedirs(output_dir, exist_ok=True)
        output_file = os.path.join(output_dir, "function_calls.json")
        if "--output" in sys.argv:
            idx = sys.argv.index("--output")
            if idx + 1 < len(sys.argv):
                output_file = sys.argv[idx + 1]
        write_json_atomically(output_file, updated_prompts)
        for index, prompt_item in enumerate(prompt):
            if not isinstance(prompt_item, dict):
                raise Error(f"il prompt {index} non e' un oggetto JSON")
            request = prompt_item.get("prompt")
            if not isinstance(request, str):
                raise Error(
                    f"il prompt {index} non contiene testo valido"
                    )
            func_name = generate_func_name(model, request, function)
            name_ok, name_msg = validate_func_name(func_name, function)
            if not name_ok:
                raise Error(name_msg)
            selected_func = next(
                (
                    item for item in function
                    if item.get("name") == func_name
                ),
                None,
            )
            if selected_func is None:
                raise Error(f"Funzione non trovata: {func_name}")
            args, _ = generate_args_with_retry(model, request, selected_func)
            args = normalize_args(request, func_name, args)
            schema_ok, schema_errors = validate_args(args, selected_func)
            heuristic_errors = extra_semantic_heuristic(
                request,
                func_name, args
                )
            if not schema_ok:
                raise Error(
                    f"[AVVISO] Prompt {index} ({func_name}"
                    f"non valido per schema: {schema_errors}"
                    )
            all_errors = schema_errors + heuristic_errors
            updated_item: dict[str, Any] = dict(prompt_item)
            updated_item.update({
                "name": func_name,
                "arguments": args,
            })
            if all_errors:
                updated_item["validation_warnings"] = all_errors
            updated_prompts.append(updated_item)
            write_json_atomically(output_file, updated_prompts)
    except Error as error:
        print(error)
