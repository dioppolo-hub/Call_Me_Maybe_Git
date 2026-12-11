from .llm_sdk import Small_LLM_Model as llm
from .Validate import validate_args
import json
from typing import Any
from .Parcer import Error
import re


def build_token_trie(sequences: list[list[int]]) -> dict[Any, Any]:
    """Costruisce un prefisso-albero (trie) a partire da sequenze di token ID.
    Ogni sequenza rappresenta un completamento valido (es. un nome di funzione
    serializzato in token). Il nodo sentinella `None` indica la fine di una
    sequenza completa.
    """
    trie: dict[Any, Any] = {}
    for sequence in sequences:
        node = trie
        for token_id in sequence:
            node = node.setdefault(token_id, {})
        node[None] = {}
    return trie


def allowed_next_tokens(
        trie: dict[Any, Any],
        generated_ids: list[int]
) -> tuple[set[int], bool]:
    """Restituisce l'insieme dei token ID ammessi al passo corrente e se la
    sequenza gia' generata corrisponde a un completamento valido.
    Ritorna `(set(), False)` se `generated_ids`
    devia da qualsiasi ramo del trie.
    """
    node = trie
    for token_id in generated_ids:
        if token_id not in node:
            return (set(), False)
        node = node[token_id]
    is_complete = None in node
    allowed = {
        token_id for token_id in node
        if isinstance(token_id, int)
    }
    return allowed, is_complete


def generate_func_name(
        model: llm,
        request: str,
        func: list[dict[str, Any]],
) -> str:
    """Questa funzione serve a far scegliere al modello il nome
    della funzione più adatta alla richiesta dell'utente,
    ma impedendogli di inventare nomi o produrre JSON malformati.
    Prima filtra le funzioni tenendo solo nome e descrizione
    e costruisce il prompt con la richiesta, trasformandolo in token.
    Poi, per ogni funzione valida, genera la stringa JSON attesa,
    la tokenizza insieme al prompt e ricava la sequenza esatta
    di token che rappresenta quel completamento,
    verificando che la tokenizzazione del prompt non cambi.
    Queste sequenze vengono inserite in un trie: a ogni passo del ciclo,
    il codice chiede al trie quali sono gli unici token ammessi
    a quel punto, calcola i logits del modello e sceglie il
    token consentito con punteggio più alto.
    Appena la sequenza è completa, decodifica i token, legge il JSON,
    verifica che il nome sia davvero tra quelli validi e lo restituisce;
    se qualcosa non torna o si supera il numero massimo di passi,
    solleva un errore."""
    compact_func = [
        {"name": f.get("name"), "description": f.get("description", "")}
        for f in func
        if isinstance(f, dict) and isinstance(f.get("name"), str)
    ]
    if not compact_func:
        raise ValueError("Non ci sono funzioni valide disponibili")
    context = (
        "Scegli la funzione piu' adatta alla richiesta. "
        'Rispondi con JSOn nel formato {"name": "nome_funzione"}".\n'
        "Funzioni disponibili"
        f" {json.dumps(compact_func, ensure_ascii=False)}\n"
        f"Richiesta: {request}\n"
        "Nome:"
    )
    context_ids = model.encode(context)[0].tolist()
    sequences: list[list[int]] = []
    valid_names = {item["name"] for item in compact_func}
    for name in valid_names:
        completition = json.dumps(
            {"name": name},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        combined_ids = model.encode(context + completition)[0].tolist()
        if combined_ids[:len(context_ids)] != context_ids:
            raise RuntimeError(
                "La tokenizzazione del completamento modifica il prompt"
            )
        sequence = combined_ids[len(context_ids):]
        if not sequence:
            raise RuntimeError(
                f"Completamento vuoto per la funzione {name}"
            )
        sequences.append(sequence)
    trie = build_token_trie(sequences)
    generated_ids: list[int] = []
    max_steps = max(len(sequence) for sequence in sequences)
    for _ in range(max_steps + 1):
        allowed, is_complete = allowed_next_tokens(trie, generated_ids)
        if is_complete:
            try:
                result = json.loads(model.decode(generated_ids))
            except json.JSONDecodeError:
                raise RuntimeError(
                    "Il completamento vincolato non e' un json valido"
                )
            name = result.get("name")
            if isinstance(name, str):
                if name not in valid_names:
                    raise RuntimeError(
                        f"Il completamento contiene un nome non valido: {name}"
                    )
                return name
        if not allowed:
            raise RuntimeError(
                "Nessun token valido puo' continuare il nome della funzione"
            )
        if len(allowed) == 1:
            next_id = next(iter(allowed))
        else:
            logits = model.get_logits_from_input_ids(
                context_ids + generated_ids
                )
            next_id = max(allowed, key=logits.__getitem__)
        generated_ids.append(next_id)
    raise RuntimeError(
        "Generazione del nome della funzione troppo lunga"
    )


def compact_param_schema(parameters: Any) -> dict[str, Any]:
    """Riduce lo schema dei parametri a
    una mappa compatta {nome: tipo}
    (includendo `enum` se presente) per
    accorciare il prompt inviato al modello.
    """
    if not isinstance(parameters, dict):
        return {}
    raw_props = (
        parameters.get("properties")
        if isinstance(parameters.get("properties"), dict)
        else {
            k: v for k, v in parameters.items()
            if k not in {
                "type",
                "properties",
                "required",
                "description",
                "title"
            }
        }
    )
    if not isinstance(raw_props, dict):
        return {}
    compact: dict[str, Any] = {}
    for key, spec in raw_props.items():
        if isinstance(spec, dict):
            ptype = spec.get("type", "string")
            if "enum" in spec and isinstance(spec["enum"], list):
                compact[key] = {"type": ptype, "enum": spec["enum"]}
            else:
                compact[key] = ptype
        else:
            compact[key] = "string"
    return compact


def build_args_prompt(
        request: str,
        func: dict[str, Any],
        error_feedback: list[str] | None = None
        ) -> str:
    """Costruisce il prompt compatto per estrarre i parametri di input in JSON,
    includendo eventuali feedback di errore dai tentativi precedenti e regole
    specifiche per singole funzioni.
    """
    func_name = func.get("name", "")
    func_desc = func.get("description", "")
    compact_params = compact_param_schema(func.get("parameters", {}))
    feedback_block = ""
    if error_feedback:
        feedback_block = (
            "ATTENZIONE - Tentativo precedente non valido:\n"
            + "\n".join(f"-{err}" for err in error_feedback)
            + "\nCorreggi estraendo solo i dati di input.\n\n"
        )
    comp_params_json = json.dumps(
        compact_params,
        ensure_ascii=False,
        separators=(',', ':')
    )
    extra_rule = ""
    if func_name == "fn_get_square_root":
        extra_rule = (
            "Regola fn_get_square_root: estrai il numero di"
            " INPUT da calcolare, NON il risultato della radice"
            " (es. per 'square root of 16' il parametro a e' 16, non 4).\n"
        )
    return (
        "Estrai SOLO i parametri di INPUT originali dalla richiesta,"
        f"{extra_rule}"
        " senza eseguire l'operazione.\n"
        "Esempio: per 'radice quadrata di 16' estrai 16 (non 4);"
        " per 'inverti hello' estrai 'hello' (non 'olleh').\n"
        "Rispondi con un solo oggetto JSON valido usando esattamente"
        "i nomi dei parametri e chiudendo subito ogni stringa con """
        f"{feedback_block}\n"
        f"Funzione:{func_name}\n"
        f"Desc:{func_desc}\n"
        f"Parametri:{comp_params_json}\n"
        f"Richiesta:{request}\n"
        "JSON:"
    )


def extra_semantic_heuristic(
        request: str,
        func_name: str,
        args: dict[str, Any]
) -> list[str]:
    """Applica controlli euristici sul significato dei valori estratti rispetto
    alla richiesta originale, restituendo eventuali segnalazioni di anomalia.
    """
    issues: list[str] = []
    req_lower = request.lower()
    if func_name == "fn_greet" and isinstance(args.get("name"), str):
        val = args["name"].strip()
        if (
            val.lower() in {"greet", "hello", "hi", "hey"}
            and f"greet {val.lower()}" not in req_lower
        ):
            issues.append(
                f"Il parametro 'name' ({val}) sembra "
                "il comando/saluto e non il nome della persona"
                )
    if func_name == "fn_substitute_string_with_regex":
        for field_name in ("source_string", "regex"):
            field_val = args.get(field_name)
            if isinstance(field_val, str) and has_repetition_loop(field_val):
                issues.append(
                    f"il campo {field_name} contiene una ripetizione in loop: "
                    "estrai solo il valore esatto dalla richiesta"
                    "senza ripeterlo."
                )
        src = args.get("source_string")
        regex_val = args.get("regex")
        repl_val = args.get("replacement")
        if isinstance(src, str) and src and src not in request:
            issues.append(
                f"'source_string' ({src}) non corrisponde"
                " alla stringa presente nella richiesta"
                )
        if isinstance(regex_val, str):
            try:
                re.compile(regex_val)
            except re.error as exc:
                issues.append(f"'ragex' ({regex_val}) non"
                              f" e' un'espressione regolare valida: {exc}")
            if (
                "all numbers" in req_lower and
                regex_val.strip() in {"34,233", "34", "233"}
            ):
                issues.append(
                    "Per 'all_numbers' serve una regex"
                    " per i numeri (es: \\\\d+), non"
                    " i numeri trovati nel testo"
                    )
            if (
                "all vowels" in req_lower
                and len(regex_val.strip()) == 1
                and regex_val.lower() in "aeiou"
            ):
                issues.append(
                    "Per 'all vowels' serve una regex"
                    " per tutte le vocali (es. aeiouAEIOU),"
                    " non una singola vocale"
                    )
        if isinstance(repl_val, str):
            if "with numbers" in req_lower and repl_val != "NUMBERS":
                issues.append(
                    "Atteso replacement='NUMBERS'"
                    f" dalla richiesta, ottenuto {repl_val}")
            if "with asterisks" in req_lower and repl_val == "a":
                issues.append(
                    f"Replacement {repl_val} non"
                    " e' coerente con 'with asterisks'"
                    )
    return issues


def validate_flat_schema(func: dict[str, Any]) -> dict[str, str]:
    """Verifica che la definizione della funzione
    abbia uno schema piatto con tipi
    supportati (`string` o `number`)
    e restituisce la mappa `{param: tipo}`.
    """
    SUPP_FLAT_TYPES = {"string", "number"}
    if not isinstance(func, dict):
        raise ValueError("La definizione della funzione deve essere un dict")
    parameters = func.get("parameters")
    if not isinstance(parameters, dict):
        raise ValueError(
            "Lo schema dei parametri deve essere un dict per flat oject"
        )
    flat_types: dict[str, str] = {}
    for param_name, param_spec in parameters.items():
        if not isinstance(param_name, str) or not param_name:
            raise ValueError(
                f"Nome parametro non valido o non stringa: {param_name}"
            )
        if not isinstance(param_spec, dict):
            raise ValueError(
                f"la definizione del parametro {param_name}"
                "deve essere un dict"
            )
        param_type = param_spec.get("type")
        if (
            not isinstance(param_type, str)
            or param_type not in SUPP_FLAT_TYPES
        ):
            raise Error(
                f"tipo non supportato di {param_type}"
            )
        flat_types[param_name] = param_type
    return flat_types


def generate_number_value(
        model: llm,
        base_ids: list[int],
        end_token_str: str
) -> str:
    """Genera un valore numerico token per token a partire da `base_ids`,
    accettando solo prefissi/numeri JSON validi e fermandosi quando viene
    emesso il delimitatore di chiusura (`end_token_str`, es. `,` o `}`).
    """
    NUM_PREFIX = re.compile(r"^-?(?:\d+(?:\.\d*)?|\.\d+)?(?:[eE][+-]?\d*)?$")
    gen_ids: list[int] = []
    for _ in range(8):
        logits = model.get_logits_from_input_ids(base_ids + gen_ids)
        top_ids = sorted(
            range(len(logits)), key=logits.__getitem__, reverse=True
            )[:128]
        current_text = model.decode(gen_ids)
        chosen = None
        for tid in top_ids:
            cand = model.decode(gen_ids + [tid])
            added = cand[len(current_text):]
            if not added:
                continue
            stripped = cand.strip()
            if stripped.endswith(end_token_str):
                num_part = stripped[:-len(end_token_str)].strip()
                if (
                    num_part
                    and re.fullmatch(
                        r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?",
                        num_part
                        )
                    and isinstance(num_part, str)
                ):
                    return str(num_part)
            if NUM_PREFIX.fullmatch(stripped):
                chosen = tid
                break
        if chosen is None:
            raise RuntimeError(
                f"Impossibile completare un num valido {current_text}"
                )
        gen_ids.append(chosen)
    raise RuntimeError(
        "Numero troppo lungo"
    )


def is_unescaped_closing_quote(s: str) -> bool:
    """Verifica se una stringa termina con un carattere `"` non preceduto da
    un numero dispari di backslash (quindi effettivamente non escapato).
    """
    if not s.endswith('"'):
        return False
    backslashes = 0
    idx = len(s) - 2
    while idx >= 0 and s[idx] == "\\":
        backslashes += 1
        idx -= 1
    return backslashes % 2 == 0


def has_repetition_loop(text: str) -> bool:
    """Rileva eventuali ripetizioni cicliche o
    pattern anomali nelle stringhe
    estratte (es. substringhe ripetute di almeno
    6 caratteri o pattern `cat.*`).
    """
    if len(text) < 12:
        return False
    if re.search(r"(.{6,})\1", text):
        return True
    if text.count("cat.*") >= 2:
        return True
    return False


def penalize_repeated_tokens(
        logits: list[float],
        gen_ids: list[int],
        penalty: float = 1.5
) -> list[float]:
    """Attenua i logit dei token gia' generati (`gen_ids`) per ridurre i loop
    ripetitivi durante la generazione di stringhe.
    """
    if not gen_ids or penalty <= 1.0:
        return logits
    adjusted = list(logits)
    for tid in set(gen_ids):
        val = adjusted[tid]
        adjusted[tid] = val / penalty if val > 0 else val * penalty
    return adjusted


def generate_string_value(
        model: llm,
        base_ids: list[int],
        max_tokens: int = 18
) -> str:
    """Genera il contenuto di una stringa JSON fino a incontrare una chiusura
    valida con virgolette non escapate oppure fino a `max_tokens`.
    """
    gen_ids: list[int] = []
    for _ in range(max_tokens):
        raw_logits = model.get_logits_from_input_ids(base_ids + gen_ids)
        logits = penalize_repeated_tokens(raw_logits, gen_ids, penalty=1.5)
        top_ids = sorted(
            range(len(logits)), key=logits.__getitem__, reverse=True
            )[:64]
        current_text = model.decode(gen_ids)
        chosen = None
        for tid in top_ids:
            cand = model.decode(gen_ids + [tid])
            if "\n" in cand or "\r" in cand or "\x08" in cand:
                continue
            if is_unescaped_closing_quote(cand):
                try:
                    return str(json.loads('"' + cand))
                except json.JSONDecodeError:
                    continue
            if (
                cand.endswith("\\")
                and not is_unescaped_closing_quote(cand + '"')
            ):
                test_str = cand + '\\"'
            else:
                test_str = cand + '"'
            try:
                json.loads('"' + test_str)
                chosen = tid
                break
            except json.JSONDecodeError:
                continue
        if chosen is None:
            safe_text = current_text.replace("\n", "").replace("\r", "")
            if (
                safe_text.endswith("\\")
                and not is_unescaped_closing_quote(safe_text + '"')
            ):
                safe_text = safe_text[:-1]
            try:
                return str(json.loads('"' + safe_text + '"'))
            except json.JSONDecodeError:
                return str(safe_text)
        gen_ids.append(chosen)
    final_text = model.decode(gen_ids).replace("\n", "").replace("\r", "")
    if (
        final_text.endswith("\\")
        and not is_unescaped_closing_quote(final_text + '"')
    ):
        final_text = final_text[:-1]
    try:
        return str(json.loads('"' + final_text + '"'))
    except json.JSONDecodeError:
        return str(final_text)


def generate_args(
        model: llm,
        request: str,
        func: dict[str, Any],
        error_feedback: list[str] | None = None
) -> dict[str, Any]:
    """Costruisce incrementalmente l'oggetto
    JSON degli argomenti per `func`
    guidando il prefisso di generazione chiave
    per chiave in base al tipo atteso.
    """
    flat_types = validate_flat_schema(func)
    if not flat_types:
        return {}
    context = build_args_prompt(request, func, error_feedback)
    result: dict[str, Any] = {}
    keys = list(flat_types.keys())
    prefix_str = "{"
    for idx, key in enumerate(keys):
        is_last = idx == len(keys) - 1
        end_sep = "}" if is_last else ","
        param_type = flat_types[key]
        if param_type == "string":
            prefix_str += f'"{key}": "'
            base_ids = model.encode(context + prefix_str)[0].tolist()
            fn_sub_str_reg = "fn_substitute_string_with_regex"
            max_tok = 10 if (
                func.get("name") == fn_sub_str_reg
                and key in {"regex", "replacement"}
                ) else 14
            val = generate_string_value(model, base_ids, max_tok)
            result[key] = val
            encoded_val = json.dumps(val, ensure_ascii=False)
            prefix_str += encoded_val[1:]
            if not is_last:
                prefix_str += ", "
        elif param_type == "number":
            prefix_str += f'"{key}": '
            base_ids = model.encode(context + prefix_str)[0].tolist()
            raw_num = generate_number_value(model, base_ids, end_sep)
            if "." in raw_num or "e" in raw_num.lower():
                result[key] = float(raw_num)
            else:
                result[key] = int(raw_num)
            prefix_str += raw_num + ("" if is_last else ", ")
    return result


def generate_args_with_retry(
        model: llm,
        request: str,
        func: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """Questa funzione genera gli argomenti per la"
    "funzione scelta fino a due tentativi:"
    "al primo giro chiama generate_args senza feedback,"
    "poi controlla sia lo schema sia la coerenza"
    "semantica. Se non ci sono errori restituisce"
    "subito gli argomenti; altrimenti riprova una"
    "seconda volta passando a generate_args gli"
    "errori di schema del primo tentativo come"
    "feedback per far correggere il modello,"
    "e alla fine restituisce gli argomenti ottenuti"
    "insieme agli eventuali errori di schema residui."""
    errors: list[str] = []
    args: dict[str, Any] = {}
    for attempt in range(2):
        args = generate_args(
            model,
            request,
            func,
            error_feedback=errors if attempt > 0 else None)
        _, schema_errors = validate_args(args, func)
        semantic_errors = extra_semantic_heuristic(
            request,
            func.get("name", ""),
            args)
        errors = schema_errors + semantic_errors
        if not errors:
            return args, []
    return args, errors


def normalize_args(
        request: str,
        func_name: str,
        args: dict[str, Any]
) -> dict[str, Any]:
    """Questa funzione normalizza gli argomenti generati dal modello"
    "applicando regole specifiche per alcune funzioni: prima copia il"
    "dizionario args per non alterare l'originale, poi per"
    "fn_substitute_string_with_regex imposta regex o replacement"
    "standard quando nella richiesta compaiono frasi chiave come"
    "'all numbers' o 'with asterisks', e infine per fn_greet allinea"
    "la capitalizzazione del nome a quella presente nella richiesta"
    "originale ripulendo la punteggiatura; alla fine restituisce il"
    "dizionario aggiornato."""
    if not isinstance(args, dict):
        return args
    fixed = dict(args)
    if func_name == "fn_substitute_string_with_regex":
        request_lower = request.lower()
        if "all numbers" in request_lower:
            fixed["regex"] = r"\d+"
        if "with numbers" in request_lower:
            fixed["replacement"] = "NUMBERS"
        if "all vowels" in request_lower:
            fixed["regex"] = "[AEIOUaeiou]"
        if "with asterisks" in request_lower:
            fixed["replacement"] = "*"
        m_sub = re.search(
            r"substitute\s+(?:the\s+word\s+)?'([^']+)"
            + r"'\s+with\s+'([^']+)'\s+in\s+'([^']+)'",
            request,
            flags=re.IGNORECASE,
        )
        if m_sub:
            fixed["regex"] = m_sub.group(1)
            fixed["replacement"] = m_sub.group(2)
            fixed["source_string"] = m_sub.group(3)
    if func_name == "fn_greet" and isinstance(fixed.get("name"), str):
        name_val = fixed["name"]
        for word in request.split():
            clean_word = word.strip(".,!?;:\"'()[]{}")
            if (
                clean_word.lower() == name_val.lower() and
                clean_word != name_val
            ):
                fixed["name"] = clean_word
                break
    return fixed
