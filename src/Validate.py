from typing import Any


def matches_json_type(value: Any, expected_type: str | None) -> bool:
    if not expected_type:
        return True
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    return True


def get_param_schema(
        func_def: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """Questa funzione estrae dalla definizione della funzione il
    dizionario dei parametri e la lista di quelli obbligatori:
    se parameters non è un dizionario restituisce vuoto.
    Quando è presente un dizionario properties, recupera quello e
    la lista required assicurandosi che sia una lista;
    altrimenti esclude le chiavi descrittive o strutturali standard,
    tratta le altre voci di parameters come proprietà dei parametri
    e considera obbligatorie tutte le relative chiavi,
    restituendo infine proprietà e campi obbligatori."""
    params = func_def.get("parameters", {})
    if not isinstance(params, dict):
        return {}, []
    if isinstance(params.get("properties"), dict):
        properties = params["properties"]
        required = params.get("required", [])
        if not isinstance(required, list):
            required = []
        return properties, required
    ignored_keys = {"type", "properties", "required", "description", "title"}
    properties = {k: v for k, v in params.items() if k not in ignored_keys}
    return properties, list(properties.keys())


def validate_func_name(
        func_name: str,
        available_funcs: list[dict[str, Any]]
) -> tuple[bool, str]:
    """Questa funzione verifica che il nome
    della funzione sia valido prima di usarlo:
    prima controlla che sia una stringa non vuota,
    poi raccoglie in un insieme tutti i nomi validi
    presenti nelle funzioni disponibili e infine
    controlla che il nome richiesto faccia parte di
    quell'elenco. Se non è valido o non esiste,
    restituisce False insieme a un messaggio che
    indica anche le opzioni ammesse; se va tutto bene,
    restituisce True e 'OK'."""
    if not isinstance(func_name, str) or not func_name.strip():
        return (False, "Il nome della funzione e' vuoto o non e' una stringa")
    valid_names: set[str] = set()
    for func in available_funcs:
        name = func.get("name")
        if isinstance(name, str):
            valid_names.add(name)
    if func_name not in valid_names:
        return (
            False,
            f"Funzione '{func_name}' non presente tra"
            + f" quelle disponibili: {sorted(valid_names)}")
    return (True, "OK")


def validate_args(
        args: Any,
        func_def: dict[str, Any]
) -> tuple[bool, list[str]]:
    """Questa funzione valida gli argomenti generati
    rispetto allo schema della funzione:
    prima controlla che args sia un dizionario,
    poi estrae proprietà e campi obbligatori
    con get_param_schema. Verifica che tutti i
    parametri obbligatori siano presenti e non nulli,
    che non ci siano parametri inattesi non previsti
    dallo schema e che i valori non nulli rispettino
    il tipo JSON atteso tramite matches_json_type.
    Alla fine restituisce True se non ci sono errori,
    insieme alla lista degli eventuali errori raccolti."""
    errors: list[str] = []
    if not isinstance(args, dict):
        return False, ["Gli argomenti devono essere un oggetto JSON (dict)"]
    properties, required = get_param_schema(func_def)
    for req_key in required:
        if req_key not in args or args[req_key] is None:
            errors.append(
                f"Parametro obbligatorio mancante o nullo: '{req_key}'"
                )
    if properties:
        unexpected = set(args.keys()) - set(properties.keys())
        if unexpected:
            errors.append(
                f"Parametri non previsti dallo schema: {sorted(unexpected)}"
                )
    for key, val in args.items():
        if key not in properties:
            continue
        prop_schema = properties[key]
        if not isinstance(prop_schema, dict):
            continue
        expected_type = prop_schema.get("type")
        if val is not None and not matches_json_type(val, expected_type):
            errors.append(
                f"Parametro '{key}': valore {val} non ammesso.\n"
                f"Valori validi: {prop_schema.get('enum', expected_type)}"
            )
    return len(errors) == 0, errors
