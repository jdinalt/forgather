# HuggingFace OpenAI API Server

A simple OpenAI API-compatible inference server for testing HuggingFace models.

The server and client should both work with other tools which support the OpenAI protocol.

---

**For Maintainers**: See [ARCHITECTURE.md](./ARCHITECTURE.md) for detailed technical documentation on the codebase structure, design patterns, and implementation details.

---

## Installation

The base Forgather install should be sufficient. 

The scripts can be executed as stand-alone executables or started from the Forgather CLI, for convenience.

## Authentication

The server requires a bearer token by default. Multi-user hosts share the
same loopback addresses, so without auth any local user could connect to a
running inference port and use a private/finetuned model.

For the full picture — how this token fits in alongside the forgather
server's own bearer token, the per-job trainer-control token, and the
TensorBoard / MkDocs spawn defaults — see the
[forgather server threat model](../forgather_server/README.md#threat-model)
and [authentication overview](../forgather_server/README.md#authentication-overview).

**Default behaviour** — if you don't pass any auth flag, the server
generates a random 64-hex-char token at startup and prints it on **stderr**:

```
inference_server auth token: 8f5b...
clients must send 'Authorization: Bearer <token>'
curl -H "Authorization: Bearer 8f5b..." http://127.0.0.1:8137/v1/models
shared token file: /home/<you>/.config/forgather/inference/8137.token
```

The auto-generated token is also written to a per-port file under
`~/.config/forgather/inference/<port>.token` (mode 0600 in a 0700 directory) and
removed when the server exits. The bundled CLI client picks it up
automatically when its `--url` resolves to a loopback host (127.0.0.1, ::1,
or localhost), so `forgather inf server` paired with `forgather inf
client` works with no auth flags on either side. The lookup is keyed by
port — a server bound to `0.0.0.0:8137` and a client connecting to
`http://127.0.0.1:8137/v1` share the same file.

For non-bundled clients (curl, OpenAI SDK calling directly, scripts),
copy the token from stderr or read it from the file. Pass it in the
`Authorization: Bearer <token>` header. The OpenAI Python SDK sends
`api_key` as the bearer token.

**Supplying a known token** — `--auth-token TOKEN` or `--auth-token-file
PATH` (mode 0600). The file form is preferred for orchestrators since
`--auth-token` is visible to other local users via `ps`. When you supply
a token explicitly the server does *not* publish it to the shared cache
file — operator-managed tokens stay where the operator put them, and the
client must be told about the token the same way.

**Disabling auth** — `--no-auth` turns the gate off entirely. The startup
banner warns prominently when this is set. Only use it on hosts where
you're the only user (or you don't care who uses the model). No cache
file is written.

**Suppressing the token in the startup banner** — `--quiet-tokens`
replaces the bearer-value-bearing launch lines (the printed token and
the `curl -H "Authorization: Bearer …"` example) with a one-line
"auth enabled (value suppressed)" message. The token still works and
is still cached to its per-port file when auto-generated, so the
local CLI client still picks it up; only the captured TTY log is
sanitized. Use this when the inference server runs under
`forgather server --demo` and the Jobs panel's TTY pane is exposed to
untrusted viewers.

Examples:

```bash
# Auto-generated token + auto-discovery (zero-config local use):
forgather inf server -m /path/to/model      # in one terminal
forgather inf client --message "hi"         # in another

# Auto-generated token consumed by curl / a custom client:
TOKEN=$(cat ~/.config/forgather/inference/8137.token)
curl -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8137/v1/models

# Known token from a file (orchestrators, multi-host, scripts):
echo -n "$(openssl rand -hex 32)" > ~/.inf-token && chmod 600 ~/.inf-token
forgather inf server -m /path/to/model --auth-token-file ~/.inf-token
forgather inf client --auth-token-file ~/.inf-token --message "hi"

# Opt out:
forgather inf server -m /path/to/model --no-auth
```

The `/health` endpoint is intentionally left open (no auth required) so
the same-origin proxy in the forgather-server can probe upstream health
before the model finishes loading. All other routes — `/v1/models`,
`/v1/chat/completions`, `/v1/completions`, `/tokenize`, `/v1/tokenize` —
require the bearer.

When the server is spawned by the forgather-server scheduler it
auto-generates a per-job token under
`~/.config/forgather/server/inference/<queue_id>.token` (mode 0600) and the same-
origin proxy adds the bearer for browser-initiated requests
transparently.


## Quick Start

**Start server**

`forgather inf server` submits the server to the `forgather server`
scheduler as a background job (manage it with `forgather job list / logs /
stop`). Append `--local-only` to run it in the foreground of the current
shell instead (Ctrl-C to stop), or `--local-fallback` to do that only when
no `forgather server` is reachable. The scheduled path parses the common
flags itself, with the same spellings as `server.py` (`-m`, `-c [PATH]`,
`-p`, `-H`, `-T`, `-a`, `-t`, ...); `--local-only` forwards every argument
to `server.py` unchanged, so it also takes the flags only `server.py`
knows (e.g. `-d/--device`, `--auth-token`).

```bash
# Single model — defaults to bfloat16 on cuda:0
forgather inf server -m /path/to/model

# Load from latest Forgather checkpoint (native loader)
forgather inf server -c -m /path/to/model

# Multi-model: one server hosts several models at once. Requests
# dispatch by the OpenAI ``model`` field. Models lazy-load on first
# use and swap between CPU and GPU memory; one model is GPU-resident
# at a time. NAME=PATH gives the routing name; bare PATH derives
# the name from the basename.
forgather inf server -m gpt2=/path/to/gpt2 -m gemma=/path/to/gemma

# Multi-model + keep every loaded model GPU-resident (no swap).
# Use when total GPU memory > sum of model sizes — avoids the
# CPU↔GPU copy on every model switch. Required on unified-memory
# hardware (DGX Spark, Grace-Hopper) where .to("cpu") still copies.
forgather inf server -m a=/path/a -m b=/path/b --keep-on-gpu

# Eager-load every entry at startup (fail-fast like single-model).
# Without this, multi-model entries load lazily on first request.
forgather inf server -m a=/path/a -m b=/path/b --eager-load
```
**Start client**

```bash
# Start in interactive (chat) mode
forgather inf client

# Perform text completion on prompt
forgather inf client --completion "Once upon a time"
```

### From Configuration File

1. **Create server configuration:**
```yaml
# server_config.yaml
model: "/path/to/your/model"
device: "cuda:0"
port: 8007
stop-sequences: ["The end", "</s>"]
```

2. **Start server:**
```bash
python server.py server_config.yaml
```

3. **Create client configuration:**
```yaml
# client_config.yaml  
url: "http://localhost:8007/v1"
max-tokens: 100
show-usage: true
repetition-penalty: 1.2
```

4. **Test with client:**
```bash
# Chat mode
python client.py client_config.yaml --message "Tell me a story"

# Completion mode with echo (default)
python client.py client_config.yaml --completion "Once upon a time"

# Pipeline mode (reads from stdin)
echo "In a magical forest" | python client.py client_config.yaml
```

## Usage

### Start the server

#### Using Command Line Arguments
```bash
forgather inf server --model microsoft/DialoGPT-medium
```

#### Using YAML Configuration File
```bash
forgather inf server server_config.yaml
```

#### Using YAML Configuration with CLI Overrides
```bash
forgather inf server server_config.yaml --port 8001 --log-level DEBUG
```

Options:
- `config`: YAML configuration file (optional positional argument)
- `-m` / `--model`: model path. **Repeatable.** Accepts either `PATH` (routing
  name derived from the basename) or `NAME=PATH` (explicit routing name).
  Required, but may instead be supplied via the config file's `models:` list.
- `--host`: Host to bind to (default: 127.0.0.1)
- `--port`: Port to bind to (default: 8137)
- `--device`: Device to use - cuda, cpu, or auto (default: cuda:0)
- `--chat-template`: Path to custom Jinja2 chat template file (optional)
- `--dtype`: Model data type (optional, see Data Types section)
- `--stop-sequences`: Custom stop sequences to halt generation (optional)
- `--ignore-eos`: Ignore EOS tokens during generation (optional, default: False)
- `--keep-on-gpu`: Multi-model only. Don't demote inactive models to CPU after
  a swap; every loaded model stays GPU-resident. Use when total GPU memory >
  sum(model sizes) or on unified-memory hardware where `.to("cpu")` still
  copies. (default: False)
- `--eager-load`: Load every configured model at startup rather than lazily
  on first request. Matches single-model's fail-fast behavior at the cost
  of startup time. (default: False; single-model setups always eager-load)
- `--log-level`: Logging level - DEBUG, INFO, WARNING, ERROR (default: INFO)

Multi-model invariants enforced at startup:
- `-c <PATH>` (specific checkpoint) is rejected with more than one `-m`. Use
  the boolean `-c` to load each model's latest checkpoint instead.
- `--device auto` is rejected with more than one `-m`; specify an explicit
  device (e.g. `cuda:0`).
- Duplicate routing names are rejected — use `NAME=PATH` to disambiguate.

**Note**: CLI arguments always override values from the configuration file.

### YAML Configuration Files

The server supports YAML configuration files for convenient parameter management and reusable configurations.

#### Server Configuration Format

Create a `server_config.yaml` file:

```yaml
# Single-model: a scalar ``model`` field.
model: "/path/to/your/model"
device: "cuda:0"
dtype: "bfloat16"

# Server configuration
host: "127.0.0.1"
port: 8007
log-level: "INFO"

# Chat template (optional)
chat-template: "/path/to/custom/template.jinja"

# Stop sequences (optional)
stop-sequences:
  - "The end"
  - "The End"
  - "</s>"
```

For multi-model setups, use a `models:` list instead. Each entry may
override the top-level dtype / stop_sequences / chat_template /
attn_implementation / cache_implementation / compile_args / use_cache —
CLI flags otherwise apply to every entry uniformly.

```yaml
device: "cuda:0"
dtype: "bfloat16"        # default for every entry below
from-checkpoint: true    # global; applies to every entry
host: "127.0.0.1"
port: 8007

# Optional global flags (the YAML equivalents of --keep-on-gpu /
# --eager-load on the CLI). Both are off by default.
keep-on-gpu: false
eager-load: false

models:
  - name: tinyllama
    path: /path/to/tinyllama
    stop_sequences: ["</s>"]
    chat_template: /path/to/template.jinja
  - name: gemma
    path: /path/to/gemma
    # dtype/etc. omitted → fall back to the top-level defaults
```

When the config carries `models:` AND the CLI passes `-m`, the CLI
wins (the config's `models:` is ignored entirely). Operators editing a
running server typically want CLI changes to take precedence.

#### Usage Patterns

```bash
# Use config file only
forgather inf server my_config.yaml

# Override specific values
forgather inf server my_config.yaml --port 8001

# Multiple overrides
forgather inf server my_config.yaml --device cpu --log-level DEBUG
```

### Chat Template Support

The server supports three chat template sources, in order of priority:

1. **Custom template file** (via `--chat-template` argument)
2. **Tokenizer's built-in template** (if available)
3. **Default fallback template** (simple format)

#### Using ChatML template
```bash
forgather inf server --model /path/to/model --chat-template /path/to/chat_templates/chatml.jinja
```

#### Narrative Template for Story-Focused Models
For models trained on story/narrative data (like tiny language models), a narrative-style template often works better:

Create `narrative_chat.jinja`:
```jinja2
{%- for message in messages %}
    {%- if message['role'] == 'system' -%}
        Once upon a time, {{ message['content'] }}

    {%- elif message['role'] == 'user' -%}
        {%- if loop.first -%}
            There was a story about {{ message['content'] }}
        {%- else -%}
            Then someone said: "{{ message['content'] }}" 
        {%- endif -%}
    {%- elif message['role'] == 'assistant' -%}
        And the story continued: {{ message['content'] }}

    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    The story goes on: 
{%- endif -%}
```

This template frames conversations as storytelling, which can improve output quality for story-focused models.

#### Standard Assistant Template
Create a traditional assistant template:
```jinja2
{%- for message in messages %}
    {%- if message['role'] == 'system' -%}
        System: {{ message['content'] }}\n\n
    {%- elif message['role'] == 'user' -%}
        User: {{ message['content'] }}\n\n
    {%- elif message['role'] == 'assistant' -%}
        Assistant: {{ message['content'] }}\n\n
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    Assistant: 
{%- endif -%}
```

### Data Types

The server supports flexible data type configuration with intelligent defaults:

**Default Behavior:**
- GPU with bfloat16 support: `bfloat16` (recommended for modern GPUs)
- GPU without bfloat16 support: `float16` 
- CPU: `float32`

**Supported Data Types:**
- `float32`, `fp32` - 32-bit floating point
- `float16`, `fp16`, `half` - 16-bit floating point
- `bfloat16`, `bf16` - 16-bit brain floating point (recommended)
- `float64`, `fp64`, `double` - 64-bit floating point

**Examples:**
```bash
# Use default (bfloat16 if supported)
forgather inf server --model /path/to/model

# Explicit bfloat16
forgather inf server --model /path/to/model --dtype bfloat16

# Use float16 for older GPUs
forgather inf server --model /path/to/model --dtype float16

# High precision for research
forgather inf server --model /path/to/model --dtype float32

# With custom stop sequences
forgather inf server --model /path/to/model --stop-sequences "<|im_end|>" "</s>"
```

### Loading Quantized Models

The server transparently loads torchao-quantized artifacts produced by
`forgather finalize --quantize`. No extra flag — the native checkpoint
loader detects quantization (from `config.json`'s `quantization_config`
block, or by scanning the saved state_dict) and installs the matching
quantized linear modules before weights load. See [QAT Training §
Evaluating Quantized Models](../../docs/trainers/qat-training.md#evaluating-quantized-models)
for the underlying mechanism.

```bash
# Quantize a finalized model (one-time, after training)
forgather finalize --quantize int8-dynamic-act-int4-weight \
    output_models/my_run /serve/my_run_int4

# Serve it — same invocation shape as for bf16 models
forgather inf server -m /serve/my_run_int4 --from-checkpoint
```

**Throughput.** Quantized serving is currently slower than bf16 on
small/medium models at batch size 1. Measured on the 4.43M Tiny Llama,
single RTX 3090, greedy 64-token completion:

| Variant | tok/s |
|---------|-------|
| bf16 baseline | 379.9 |
| `int8-dynamic-act-int4-weight` | 61.9 |

The slowdown is the per-matmul dequant overhead being a large fraction
of the work in a small model. Quantization wins (memory footprint,
longer context, larger batch) appear at scale; benchmark your own
setup before deploying.

**Dtype interaction.** `--dtype` controls the unquantized layers (norms,
embeddings, residuals) and the dequant target. The recipe controls
activation/weight precision for the quantized linears. The default
`bfloat16` is the right choice unless you have a specific reason to
override.

**Device placement.** Quantized linears are CUDA-bound for the v1
recipes. CPU serving of quantized models is not currently supported.

### Stop Sequences

The server supports flexible stop sequence configuration to control when generation should halt:

**Default Behavior:**
- EOS token is always included as a stop criterion
- Models typically learn when to stop during training

**Custom Stop Sequences:**
- Single tokens: `"</s>"`, `"<|endoftext|>"`
- Multi-token sequences: `"<|im_end|>"`, `"Human:"`
- Multiple sequences: `--stop-sequences "<|im_end|>" "</s>" "Human:"`

**Examples:**
```bash
# ChatML format stopping
forgather inf server --model /path/to/model --stop-sequences "<|im_end|>"

# Multiple stop sequences
forgather inf server --model /path/to/model --stop-sequences "</s>" "<|endoftext|>" "Human:"

# Instruct format stopping
forgather inf server --model /path/to/model --stop-sequences "### Human:" "### Assistant:"
```

### EOS Token Control

By default, generation stops when the model produces an EOS (End-Of-Sequence) token. You can override this behavior to force the model to generate exactly `max_tokens` tokens regardless of EOS.

**Server-level default**:
```bash
# All requests will ignore EOS by default
forgather inf server --model /path/to/model --ignore-eos
```

**Request-level override** (using client):
```bash
# Ignore EOS for this specific request
forgather inf client --completion "Once upon a time" --max-tokens 512 --ignore-eos

# Or with Python OpenAI client
python -c "
from openai import OpenAI
client = OpenAI(base_url='http://localhost:8137/v1', api_key='<server-printed token>')
response = client.completions.create(
    model='test',
    prompt='Once upon a time',
    max_tokens=512,
    extra_body={'ignore_eos': True}
)
print(response.choices[0].text)
"
```

**Use cases**:
- Benchmarking: Generate fixed-length outputs for fair comparison
- Data generation: Produce exactly N tokens for datasets
- Testing: Verify model behavior at maximum context length

**Note**: Other stop conditions (max_tokens, stop_sequences) still apply when `ignore_eos` is enabled.

## Logging

The server uses structured logging with detailed request/response information:

### Log Levels
- `DEBUG`: Detailed debugging information
- `INFO`: Request details, token IDs, and decoded text with special tokens (default)
- `WARNING`: Important warnings (e.g., dtype fallbacks)
- `ERROR`: Error conditions

### What's Logged at INFO Level
For each request, the server logs:
- Request ID and parameters (model, max_tokens, temperature, etc.)
- Individual chat messages with content
- Formatted prompt text
- Input token IDs and decoded text with special tokens (BOS, EOS, etc.)
- Generated token IDs and decoded text with special tokens
- Final response text (cleaned)
- Token usage statistics

### Example Log Output
```
2025-08-05 18:15:03,770 - root - INFO - [chatcmpl-c814be94] New chat completion request: model=test-model, max_tokens=30, temperature=0.7, top_p=1.0, messages_count=2
2025-08-05 18:15:03,771 - root - INFO - [chatcmpl-c814be94] Message 0: role=system, content='You are a helpful assistant.'
2025-08-05 18:15:03,771 - root - INFO - [chatcmpl-c814be94] Message 1: role=user, content='What is 2+2?'
2025-08-05 18:15:03,771 - root - INFO - [chatcmpl-c814be94] Input token IDs: [1, 4444, 29901, 887, 526, 263, 8444, 20255, 29889, 13, 13, 2659, 29901, 1724, 338, 29871, 29906, 29974, 29906, 29973, 13, 13, 7900, 22137, 29901, 29871]
2025-08-05 18:15:03,772 - root - INFO - [chatcmpl-c814be94] Generated tokens with special tokens: 'The answer is 4! I'm here to provide accurate information and support in a range of topics, from math to emotional well-be</s>'
2025-08-05 18:15:03,772 - root - INFO - [chatcmpl-c814be94] Response text (clean): 'The answer is 4! I'm here to provide accurate information and support in a range of topics, from math to emotional well-be'
```

## CLI Client Tool

A dedicated CLI client (`client.py`) is provided for easy interaction with the server using the official OpenAI Python client, ensuring full compatibility.

### Usage

#### YAML Configuration for Client

The client supports YAML configuration files for convenient parameter management:

**Create `client_config.yaml`:**
```yaml
# Connection settings
url: "http://localhost:8007/v1"
model: "my-model"

# Generation parameters
max-tokens: 60
temperature: 0.8
top-p: 0.9
show-usage: true

# HuggingFace generation parameters
repetition-penalty: 1.2
top-k: 40
no-repeat-ngram-size: 2
```

**Usage with configuration:**
```bash
# Use config file
forgather inf client client_config.yaml --message "Tell me a story"

# Override config values
forgather inf client client_config.yaml --message "Hello" --max-tokens 30 --temperature 0.5

# Completion mode with config
forgather inf client client_config.yaml --completion "Once upon a time"
```

#### Single Message
```bash
# Basic usage
forgather inf client --message "Hello, how are you?"

# With custom server URL
forgather inf client --message "What's 2+2?" --url http://localhost:8001/v1

# With system prompt
forgather inf client --message "Tell me a joke" --system "You are a funny comedian"

# Show token usage
forgather inf client --message "Explain AI" --show-usage --max-tokens 200
```

#### Text Completion (Completions API)
The server also supports the older `/v1/completions` endpoint for raw text completion without chat formatting. **By default, the prompt is included in the output (echo enabled)** for better pipeline compatibility.

```bash
# Basic text completion (includes prompt in output by default)
forgather inf client --completion "Once upon a time"

# With custom parameters
forgather inf client --completion "The weather today is" --max-tokens 50 --temperature 0.8

# Disable echo (only show generated text)
forgather inf client --completion "Python is" --no-echo --max-tokens 30

# With stop sequences
forgather inf client --completion "Q: What is AI? A:" --stop "Q:" --max-tokens 100

# Show detailed usage information
forgather inf client --completion "Hello world" --show-usage

# Advanced generation parameters for better quality
forgather inf client --completion "Once upon a time" --repetition-penalty 1.2 --top-k 50 --max-tokens 100

# Multiple parameters for fine control
forgather inf client --completion "The story begins" --repetition-penalty 1.1 --no-repeat-ngram-size 3 --top-k 40 --num-beams 2
```

#### Pipeline Support (Stdin Input)
The client supports reading prompts from stdin, making it perfect for Unix pipelines:

```bash
# Pipe from file
cat prompt.txt | python client.py --max-tokens 50

# Pipe from echo
echo "The brave knight ventured forth" | python client.py --max-tokens 40

# Pipe with config file
cat story_prompt.txt | python client.py client_config.yaml

# Pipe with parameters and output redirection
echo "In a distant galaxy" | python client.py --max-tokens 60 --temperature 0.8 > story_output.txt

# Chain operations (completion only, no prompt)
echo "Once upon a time" | python client.py --no-echo --max-tokens 100 | grep -v "Usage:"
```

**Pipeline Benefits:**
- **Echo by default**: Includes original prompt for context
- **Stream-friendly**: Outputs to stdout for redirection
- **Config compatible**: Works with YAML configurations
- **Scriptable**: Perfect for automation and batch processing

#### Interactive Chat Mode
```bash
# Start interactive session
forgather inf client

# With system prompt
forgather inf client --system "You are a helpful coding assistant"

# Custom generation parameters
forgather inf client --temperature 0.9 --max-tokens 1000
```

#### Utility Commands
```bash
# Check server health
forgather inf client --health

# List available models
forgather inf client --list-models

# Connect to different server
forgather inf client --health --url http://localhost:8001/v1
```

#### Interactive Commands
When in interactive mode, use these commands:
- `/clear` - Clear conversation history
- `/system <message>` - Set or change system prompt
- `/help` - Show available commands
- `quit`, `exit`, or `q` - Exit interactive mode

#### Client Options

**Configuration:**
- `config` - YAML configuration file (optional positional argument)

**Basic Options:**
- `--url` - Server base URL (default: http://localhost:8137/v1)
- `--model` - Model name (default: inference-server)
- `--max-tokens` - Maximum tokens to generate (default: 512)
- `--temperature` - Sampling temperature (default: 0.7)
- `--top-p` - Top-p sampling (default: 1.0)
- `--system` - System prompt (chat mode only)
- `--show-usage` - Display token usage information

**Mode Options:**
- `--message` - Single message to send (chat mode)
- `--completion` - Generate text completion for the given prompt
- `--interactive` - Run in interactive chat mode
- `--stop` - Stop sequences for completion mode (can specify multiple)
- `--echo` - Echo the prompt in the completion response (default for completion mode)
- `--no-echo` - Don't echo the prompt in the completion response

**Input Methods:**
- Command line argument: `--completion "prompt text"`
- Standard input (stdin): `echo "prompt text" | python client.py`
- File input: `cat prompt.txt | python client.py`

**Advanced Generation Parameters:**
- `--repetition-penalty` - Repetition penalty (e.g., 1.2 to reduce repetition)
- `--no-repeat-ngram-size` - Size of n-grams to avoid repeating
- `--top-k` - Top-k sampling parameter
- `--num-beams` - Number of beams for beam search
- `--min-length` - Minimum length of generated sequence
- `--seed` - Random seed for reproducible generation
- `--ignore-eos` - Ignore EOS tokens (continue past EOS until max_tokens or stop_sequence)

### Test with curl

#### Chat Completions
```bash
curl -X POST http://localhost:8137/v1/chat/completions \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "microsoft/DialoGPT-medium",
    "messages": [
      {"role": "user", "content": "Hello, how are you?"}
    ],
    "max_tokens": 100
  }'
```

#### Text Completions
```bash
curl -X POST http://localhost:8137/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "test-model",
    "prompt": "Once upon a time",
    "max_tokens": 50,
    "temperature": 0.8
  }'
```

#### With HuggingFace Parameters
```bash
curl -X POST http://localhost:8137/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "test-model",
    "prompt": "The quick brown fox",
    "max_tokens": 50,
    "temperature": 0.7,
    "repetition_penalty": 1.2,
    "top_k": 40,
    "no_repeat_ngram_size": 3
  }'
```

#### Per-Token Scoring (echo + logprobs + max_tokens=0)

The `/v1/completions` endpoint supports OpenAI legacy "score-the-prompt" mode: setting
`echo=true`, `logprobs=K`, and `max_tokens=0` runs a single forward pass on the prompt
and returns per-token log-probabilities (and the top-K alternatives at each position)
instead of generating new text. Useful for analyzing how a model scores existing text
and for token-level visualizations. Same request shape as vLLM.

```bash
curl -X POST http://localhost:8137/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "test-model",
    "prompt": "The cat sat on the",
    "echo": true,
    "logprobs": 10,
    "max_tokens": 0
  }'
```

Response shape (the relevant `logprobs` block under `choices[0]`):

```json
{
  "logprobs": {
    "tokens": ["The", " cat", " sat", " on", " the"],
    "token_logprobs": [null, -8.21, -3.04, -1.97, -0.45],
    "top_logprobs": [
      null,
      {" cat": -3.04, " dog": -3.42, " quick": -4.10, "...": "..."},
      "..."
    ],
    "text_offset": [0, 3, 7, 11, 14]
  }
}
```

Position 0 is `null` because a causal LM has no prediction for the first token.
Per-token cross-entropy loss is `-token_logprobs[i]`; perplexity is `exp(loss)`.

**Forgather extension — `token_entropies`:** the response also includes a
non-standard `token_entropies` field — the Shannon entropy (nats) of the full
vocabulary distribution at each prediction position, aligned with
`token_logprobs` (index 0 is `null`). Unlike the OpenAI-standard top-K
logprobs, this needs the full distribution and can't be reconstructed by the
client. OpenAI / vLLM do not return this field; clients should treat it as
optional and fall back to loss when absent.

**Forgather extension — `score_max_length`:** caps the prompt-tokenization
length on this scoring path only (default 2048). Lets a client widen / tighten
the cap without redeploying. Ignored outside the scoring shape and by vLLM.

```json
{
  "model": "test-model",
  "prompt": "...long text...",
  "echo": true,
  "logprobs": 10,
  "max_tokens": 0,
  "score_max_length": 4096
}
```

### Test with OpenAI Python client

#### Chat Completions
```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8137/v1",
    api_key="<token printed on server stderr>",  # used as Bearer token
)

response = client.chat.completions.create(
    model="test-model",
    messages=[
        {"role": "user", "content": "Hello, how are you?"}
    ],
    max_tokens=100
)

print(response.choices[0].message.content)
```

#### Text Completions
```python
response = client.completions.create(
    model="test-model",
    prompt="Once upon a time",
    max_tokens=50,
    temperature=0.8
)

print(response.choices[0].text)
```

#### Using HuggingFace Parameters with extra_body
For advanced generation parameters, use the `extra_body` parameter to pass HuggingFace-specific options:

```python
response = client.completions.create(
    model="test-model",
    prompt="The story begins with",
    max_tokens=100,
    temperature=0.7,
    extra_body={
        "repetition_penalty": 1.2,
        "top_k": 40,
        "no_repeat_ngram_size": 3,
        "num_beams": 2
    }
)

print(response.choices[0].text)
```

This mechanism allows you to use any HuggingFace generation parameter while maintaining compatibility with the OpenAI client library.

## API Endpoints

- `GET /v1/models` - List configured models. Each entry carries the standard
  OpenAI fields plus two Forgather extensions: `x_state` (`unloaded` | `cpu` |
  `gpu`) reflecting the registry's current lifecycle state, and `x_model_path`
  with the backing filesystem path. Useful for checking which model is on
  GPU right now without instrumenting the server. Multi-model servers list
  every configured entry; single-model servers list one.
- `POST /v1/chat/completions` - Create chat completion (streaming + non-streaming).
  In multi-model mode the request's OpenAI `model` field selects which entry
  serves the request. Unknown name → HTTP 404 with the list of available
  routing names in the response body.
- `POST /v1/completions` - Create text completion (streaming + non-streaming).
  Also handles the per-token scoring shape: `echo=true, logprobs=K, max_tokens=0`
  short-circuits to a single forward pass and returns per-token logprobs +
  top-K alternatives — see "Per-Token Scoring" above.
- `POST /tokenize`, `POST /v1/tokenize` - vLLM-compatible tokenize endpoint;
  renders chat templates and returns token IDs (and, as a Forgather extension,
  the rendered prompt string in `prompt`).
- `GET /health` - Health check (intentionally unauthenticated so the
  forgather-server's same-origin proxy can probe upstream readiness before
  the model finishes loading).

## Features

- **OpenAI API Compatibility**: Full support for both chat completions and text completions endpoints
- **Multi-Model Hosting**: One server can host any number of models; requests
  dispatch by the OpenAI `model` field. Models lazy-load on first use and
  swap between CPU and GPU memory, with `--keep-on-gpu` to pin every model
  to VRAM and `--eager-load` for fail-fast startup. See the multi-model
  examples in **Quick Start** and the YAML `models:` list in **Server
  Configuration Format**.
- **Per-Token Scoring**: `echo + logprobs + max_tokens=0` runs a single forward
  pass and returns per-token logprobs + top-K alternatives in OpenAI's
  legacy-completions shape. Plus a Forgather extension field `token_entropies`
  carrying full-vocab Shannon entropy at each prediction position. The
  forgather-server's webui Inference > Analyze tab consumes this directly.
- **YAML Configuration Support**: Both server and client support YAML config files with CLI override capability
- **HuggingFace GenerationConfig Integration**: Automatically loads generation_config.json from model directories
- **HuggingFace Generation Parameters**: Comprehensive support for all HuggingFace generation options
- **Flexible Chat Templates**: Support for custom Jinja2 templates, including narrative templates for story models
- **Stop Sequence Control**: Configurable stop sequences for precise generation control
- **Data Type Support**: Intelligent dtype selection with bfloat16, float16, and float32 support
- **Automatic Device Selection**: Smart GPU/CPU device placement
- **Detailed Logging**: Structured request/response logging with token-level information
- **Token Usage Tracking**: Accurate prompt, completion, and total token counts
- **EOS Token Control**: Configurable EOS token handling - stop on EOS (default) or ignore to generate exact token counts
- **Extra Body Parameter Support**: Client supports HuggingFace parameters via OpenAI's extra_body mechanism
- **Pipeline Support**: Stdin input support for Unix-style command chaining and automation
- **Smart Echo Defaults**: Completion mode includes prompt by default for better pipeline compatibility

## HuggingFace Generation Parameters

The server supports all major HuggingFace generation parameters for fine-tuning model behavior:

**Repetition Control:**
- `repetition_penalty` - Penalty for repeating tokens (default: None)
- `no_repeat_ngram_size` - Prevent repeating n-grams (default: None)
- `encoder_no_repeat_ngram_size` - For encoder-decoder models (default: None)

**Sampling Parameters:**
- `top_k` - Top-k sampling (default: None, uses model default)
- `typical_p` - Typical sampling parameter (default: None)
- `temperature` - Sampling temperature (default: 0.7 for chat, 1.0 for completions)
- `top_p` - Nucleus sampling (default: 1.0)

**Beam Search:**
- `num_beams` - Number of beams for beam search (default: 1)
- `num_beam_groups` - Diverse beam search groups (default: None)
- `diversity_penalty` - Penalty for diverse beam search (default: None)
- `length_penalty` - Length penalty for beam search (default: None)

**Length Control:**
- `min_length` - Minimum generation length (default: None)
- `max_new_tokens` - Maximum new tokens to generate (default: varies)
- `early_stopping` - Stop at EOS token (default: True)

**Other Options:**
- `seed` - Random seed for reproducible generation (default: None)
- `guidance_scale` - Classifier-free guidance scale (default: None)
- `bad_words_ids` - Token IDs to avoid (default: None)

## Limitations

- Multi-token stop sequences require post-processing (slight performance impact)
- Requests serialize on the registry's `asyncio.Lock`. Concurrent requests
  to *the same* model don't batch — each runs `model.generate()` end-to-end
  before the next starts. Concurrent requests to *different* models
  serialize on the same lock and trigger a CPU↔GPU swap between them
  (unless `--keep-on-gpu` is set). The server is sized for low-concurrency
  research workloads, not high-QPS production serving; pair it with vLLM
  or similar if you need batching.