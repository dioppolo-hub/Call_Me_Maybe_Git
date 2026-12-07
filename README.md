*This project has been created as part of the 42 curriculum by dioppolo.*

# Call Me Maybe

## Description

Call Me Maybe converts natural-language requests into structured function calls.
It reads prompts and function definitions from JSON files, asks the
`Qwen/Qwen3-0.6B` language model to select a function and extract its arguments,
validates the generated values, and writes the results as JSON.

The project focuses on function selection, argument extraction, JSON handling,
and constrained decoding. The implementation currently constrains function-name
generation; argument generation is validated after generation and is not yet
constrained token by token. See [Algorithm](#algorithm) and
[Performance analysis](#performance-analysis) for details.

## Instructions

### Requirements

- Python 3.10 or later
- [uv](https://docs.astral.sh/uv/)
- The provided `llm_sdk` package
- Network access and enough disk space for the model files on the first run

### Installation

From the project root, install the dependencies declared by the project:

```bash
uv sync
```

The project uses Pydantic for data-model support and NumPy as specified by the
project requirements. The provided SDK is used through its public interface.
Its supplied implementation currently imports PyTorch, Transformers, and
Hugging Face Hub; this appears to conflict with the subject's explicit ban on
those packages. Clarify with the project evaluator whether the supplied SDK is
an exception before submission.

### Run

Run with the default input and function-definition files:

```bash
uv run python -m src
```

Or provide paths explicitly:

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json
```

The application reads `data/input/function_calling_tests.json` and
`data/input/functions_definition.json` by default. The `--input`,
`--functions_definition`, and `--output` options allow custom paths. The current
implementation's default output filename is
`data/output/function_calls.json`.

The model files are downloaded into the Hugging Face cache on first use. If the
default cache directory is unavailable, set `HF_HOME` to a writable location:

```bash
mkdir -p /path/to/writable/huggingface-cache
HF_HOME=/path/to/writable/huggingface-cache uv run python -m src
```

### Make targets

The Makefile provides:

```bash
make install
make run
make debug
make clean
make lint
make lint-strict
```

## Algorithm

### Function selection

1. The parser loads the function definitions and prompts from JSON.
2. The generation code builds a selection prompt containing the request and
   the available function names and descriptions.
3. For each available name, it tokenizes the expected JSON completion. It
   checks that adding the completion did not change the tokenization of the
   prompt.
4. It inserts the valid completion token sequences into a trie. Shared token
   prefixes are represented by shared paths in the trie.
5. At each generation step, the trie supplies the allowed next tokens. The
   model's logits are used to select the highest-scoring allowed token.
6. Once a completion is complete, it is decoded, parsed as JSON, and checked
   against the set of available function names.

This constrains the function name to one of the definitions supplied in the
input file.

### Argument extraction and validation

The selected function, its parameter schema, and the request are included in a
prompt to the model. The current argument generator selects the highest-logit
token from the full vocabulary for up to 64 steps, then attempts to parse a JSON
object. The program checks for missing parameters and validates argument types
against the function definition. It can retry generation with validation
feedback and applies a small number of function-specific normalization rules.

These checks happen after generation. They do not prevent an invalid token
from being generated, so this part does **not** implement the subject's required
schema-constrained decoding.

## Design decisions

- **Trie for function names:** the set of valid function names is finite, so a
  trie can restrict each next token to prefixes of valid completions.
- **Model-based selection:** function choice is made from the model's logits;
  heuristic checks are applied to arguments, not to choose the function.
- **Post-generation validation:** argument values are checked against the
  function schema, and one retry can use validation feedback.
- **Atomic JSON writing:** output is written to a temporary file and then
  replaced into place to reduce the chance of leaving a partially written
  result.
- **SDK boundary:** application code calls the SDK's public `encode`, `decode`,
  and `get_logits_from_input_ids` methods rather than accessing its private
  attributes.
- **Pydantic:** the parser is a Pydantic model. The loaded JSON entries are
  currently represented as generic dictionaries rather than dedicated
  Pydantic models.

## Performance analysis

No measured accuracy or runtime benchmark is currently available. The subject
sets targets of at least 90% correct function selection and argument extraction,
100% valid schema-compliant JSON, and processing within five minutes on
standard hardware. These targets should be measured against varied prompts and
function definitions before claiming they are met.

Function-name generation only considers allowed trie tokens, which guarantees
that a completed name is among the supplied candidates, provided generation
finishes successfully. Argument generation has no equivalent token-level
constraint. Post-generation checks can detect some errors, but they do not
guarantee valid output for every input.

## Challenges

- **Token boundaries:** tokenizing a prompt and its completion together can
  produce a different token sequence than tokenizing the prompt alone. The
  implementation checks for this before building the trie.
- **Small-model output reliability:** prompts alone do not guarantee that
  generated arguments are valid JSON or match the schema. The current code
  addresses this with parsing, validation, and a retry, but full constrained
  decoding for arguments remains to be implemented.
- **Model setup:** downloading model files requires network access, cache
  storage, and a writable cache directory.
- **SDK dependency ambiguity:** the supplied SDK imports libraries that the
  subject also explicitly prohibits. This needs clarification from the
  evaluator.

## Testing strategy

No automated test suite is currently included. Before submission, test the
program with:

1. The provided input and function-definition files.
2. Custom paths supplied through all three command-line options.
3. Missing files, invalid JSON, and JSON with an invalid top-level shape.
4. Prompts with missing or malformed `prompt` fields.
5. Different function sets, including names with shared prefixes and functions
   with multiple arguments.
6. Empty strings, large numbers, special characters, ambiguous requests, and
   values with incorrect types.
7. The output parsed back with Python's `json` module and checked for exactly
   the required keys and parameter types.

Run the configured static checks with:

```bash
make lint
```

The checks and model-backed runs should be completed in the target environment;
the accuracy, runtime, and reliability targets above have not been benchmarked
in this README.

## Example usage

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json
```

The subject's required result shape is:

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {
      "a": 2,
      "b": 3
    }
  }
]
```

**Current implementation note:** the program currently writes the argument
object under the key `arguments`, not `parameters`. Update the output
serialization before treating it as compliant with the required result format.

## Resources

- [Python `json` module](https://docs.python.org/3/library/json.html)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [uv documentation](https://docs.astral.sh/uv/)
- [Qwen3-0.6B model](https://huggingface.co/Qwen/Qwen3-0.6B)
- The `llm_sdk` package and project subject supplied with the assignment

### Use of AI

AI assistance was used to explain trie-based token selection, review the
implementation against the subject, and help draft this README. It was not used
to claim unmeasured accuracy or performance results. The project author should
review and understand every implementation and documentation detail before
submission.
