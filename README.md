*This project has been created as part of the 42 curriculum by dioppolo.*

## Description

**Call Me Maybe** is a Python function-calling tool that translates natural language requests into structured, schema-validated function calls using constrained decoding with a small language model (`Qwen/Qwen3-0.6B` by default via `llm_sdk`).

Rather than relying on free-form prompting—where small models frequently produce malformed JSON, hallucinate function names, or mismatch parameter types—the project enforces structural and type constraints token-by-token during generation, writing valid JSON output to `data/output/function_calling_results.json`.

## Instructions

### Installation

1. Clone the repository and enter the project directory:

   ```bash
   git clone <repository-url>
   cd <repository-directory>
   ```

2. Ensure `llm_sdk/` is placed in the project root alongside `src/`.

3. Install dependencies and initialize the environment with `uv`:

   ```bash
   make install
   ```

   *(Alternatively, run `uv sync` directly.)*

### Execution

Run the pipeline using `uv` or the provided `Makefile`:

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json
```

Or via `Makefile`:

```bash
make run
make debug
make lint
make lint-strict
make clean
```

## Algorithm explanation

The generation pipeline is split into two stages: **function selection** and **argument extraction**, both guided by constrained decoding over logits returned by `Small_LLM_Model.get_logits_from_input_ids`:

### Function selection (`generate_func_name`)

- For each valid function name in `functions_definition.json`, the expected completion string `{"name": "<func_name>"}` is tokenized alongside the prompt prefix (`context`).
- Only completions whose prefix token IDs match `context_ids` cleanly (avoiding tokenizer boundary drift) are inserted into a prefix tree (trie) where `None` marks valid completion endpoints.
- At each decoding step, `allowed_next_tokens` returns the permitted token IDs from the trie. When multiple tokens are allowed, logits are queried from the model and the highest-scoring valid token is selected until a complete, valid JSON object is decoded and verified against allowed function names.

### Schema-guided argument extraction (`generate_args`)

- The parameter schema is normalized and validated before generation.
- The output JSON object is constructed key by key (`{"param": ...}`), injecting exact parameter names and structural delimiters so the model cannot invent keys or break object syntax.
- For each parameter type, token generation is constrained to valid representations (for example, valid JSON numeric prefixes/tokens up to the closing delimiter for numbers, and valid string tokens without unescaped control characters or premature unescaped quotes for strings).

### Validation and atomic persistence

- Generated arguments are checked against the function schema and type rules (`matches_json_type` and `validate_args`), with retry feedback when needed.
- Results are written atomically to disk (`write_json_atomically` using a temporary PID-suffixed file, `flush()`, `os.fsync()`, and `os.replace()`) so partial writes never corrupt the output file.

## Design decisions

- **Prefix trie for function names:** Constraining function selection to a trie of exact serialized JSON completions guarantees zero hallucinated function names and syntactically valid output on the first pass.
- **Deterministic key injection for arguments:** Building the JSON skeleton incrementally (`"key": `) removes structural syntax errors and ensures keys match the function schema.
- **Pydantic models & explicit output projection:** `Parser` uses `pydantic.BaseModel`, and output records emit strictly `prompt`, `name`, and `parameters` with no extra keys or prose.
- **Atomic file writes:** Writing via a temporary file + `fsync` + `os.replace` prevents truncated or corrupted JSON files if execution is interrupted.
- **Graceful error handling:** Missing files, invalid JSON inputs, and malformed CLI flags raise controlled errors and print clear messages instead of crashing with unhandled tracebacks.

## Performance analysis

- **JSON validity:** 100% of completed records produce parseable JSON matching the required `prompt`, `name`, and `parameters` structure.
- **Accuracy:** Tested with `Qwen/Qwen3-0.6B` across function selection and parameter extraction prompts (target benchmark: 90%+ accuracy across standard and edge-case prompts).
- **Speed:** Processes standard test suites well under the 5-minute requirement on standard hardware; single-token allowed branches (`len(allowed) == 1`) avoid unnecessary forward passes.
- **Reliability:** Handles missing input files, malformed JSON, empty/invalid function schemas, and unexpected runtime exceptions without crashing.

## Challenges faced

- **Tokenizer subword boundaries:** Concatenating prompt text and completion strings can occasionally alter token boundaries. Checking `combined_ids[:len(context_ids)] == context_ids` catches boundary mismatches early rather than silently corrupting token sequences.
- **Malformed JSON and type mismatches from a 0.6B model:** Small models can emit trailing characters, unclosed quotes, or stringified numbers/booleans. Step-level token filtering plus schema validation (`validate_args`) and retry feedback prevents invalid types from slipping through.
- **Partial output on interruption:** Direct file overwrites can leave incomplete JSON if interrupted mid-run. Atomic replacement via a temporary file and `os.replace` keeps the output file consistent.

## Testing strategy

- **CLI & input error testing:** Verified behavior with missing files, invalid JSON syntax, non-list root JSON, and missing flag values (`--input`, `--functions_definition`, `--output`).
- **Schema & type validation testing:** Checked `string`, `number`, `integer`, `boolean`, `array`, and `object` type checks, required fields, and unexpected keys.
- **Edge-case prompt testing:** Tested prompts with empty strings, large/decimal/negative numbers, special characters, punctuation, and multiple parameters.
- **Static analysis:** Verified formatting and typing with `flake8` and `mypy` (`--warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs`, plus `--strict`).

## Example usage

### Default paths (`data/input/` -> `data/output/function_calling_results.json`)

```bash
uv run python -m src
```

### Custom input, function definitions, and output path

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json
```

### Sample output (`data/output/function_calling_results.json`)

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {
      "a": 2,
      "b": 3
    }
  },
  {
    "prompt": "Reverse the string 'hello'",
    "name": "fn_reverse_string",
    "parameters": {
      "s": "hello"
    }
  }
]
```

## Resources

- [Qwen3-0.6B Model Card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [JSON Schema Specification](https://json-schema.org/)
- [Pydantic Documentation](https://docs.pydantic.dev/)
- [Python `typing` & `mypy` Documentation](https://mypy.readthedocs.io/)
- 42 *Call Me Maybe* Subject Specification (v1.5)