# Pydantic SGR

A small, executable implementation of Schema-Guided Reasoning (SGR) on top of
[PydanticAI](https://ai.pydantic.dev/), plus a source-traceable LM Studio
comparison harness against the original
[SGR Agent Core](https://github.com/vamplabAI/sgr-agent-core) and a conventional
PydanticAI tool-calling agent.

This repository is an alpha research harness, not another agent platform. Its
purpose is to isolate the useful SGR mechanism: the model proposes one typed
transition, while the host validates it, enforces hard budgets, executes at most
one registered action, records a bounded observation, and repeats.

## The short verdict

SGR Agent Core is real software and it is a framework. It contains a reusable
agent base, several agent implementations, a factory/configuration layer, an
OpenAI-compatible server, CLI and ACP entry points, and research-oriented tools.
It is not fiction.

That does **not** establish that SGR is generally better than ordinary tool
calling. Upstream's published SimpleQA number is an absolute system result that
uses an external leaderboard for comparison; it is not a controlled SGR-versus-
ReAct run on the same model, prompts, tools, and budgets. The package also labels
itself `Development Status :: 3 - Alpha`, while its README says “Production
Ready”. I would treat it as alpha until the exact deployment has its own evals.

My default choice is simpler:

1. Pick the model from task-level evals, not the task to excuse a weak model.
2. Use normal PydanticAI tool calling when a capable compact model handles the
   task reliably.
3. Add this small SGR loop only when one-action transitions, typed intermediate
   state, explicit budgets, or a text-only fallback materially help.
4. Use the full upstream framework when its ready-made research agents,
   configuration/server surface, streaming, CLI, or ACP integration are the
   product you actually need.

The text-only path is portability and controlled degradation. It is not an
argument for keeping an 8B model that fails the real task when another 8B model
passes it.

## Architecture

```text
question
   ↓
model proposes one NextStep
   ↓
Pydantic validates the discriminated action and its arguments
   ↓
host checks iteration/tool/request budgets
   ↓
host executes one explicitly registered tool, or accepts finish
   ↓
bounded observation + append-only trace → next transition
```

Every `NextStep` contains:

- `decision`: a short auditable summary, not private chain-of-thought;
- `evidence`: short facts from the request or prior observations;
- `remaining_steps`: the model's estimate; the host owns the actual limit;
- `action`: exactly one discriminated tool action or `finish`.

Tool argument models are composed into the output schema dynamically. Unknown
fields are rejected. Sync handlers run off the event loop; async handlers are
awaited. Iterations, tool calls, model requests, observation size, and output
retries are independently bounded.

## Three wire modes

| Mode | Provider request | Function calling | Observation history |
|---|---|---:|---|
| `native` | PydanticAI `NativeOutput` / JSON Schema | Not used for SGR actions | Matched tool-call/tool-result messages |
| `text` | Plain prompt and plain JSON response | Not used | Explicit trusted host turn |
| `auto` | Native first; text only on a protocol-capability failure | Not used for SGR actions | Depends on effective mode |

`text` sends neither `response_format` nor tool definitions. It embeds the JSON
Schema in the instructions, parses raw JSON with Pydantic, and can therefore run
against a model endpoint with neither structured output nor function calling.
The model still needs to follow JSON syntax reliably; this code cannot manufacture
capability the model does not have.

`auto` does not hide transport errors, authentication failures, timeouts, or a
broken backend by silently retrying another protocol. It falls back only when
the native output protocol itself is unsupported or invalid.

## Quick start with LM Studio

LM Studio exposes OpenAI-compatible chat completions, including optional
[structured output](https://lmstudio.ai/docs/developer/openai-compat/structured-output)
and [tool use](https://lmstudio.ai/docs/developer/openai-compat/tools).

```bash
git clone https://github.com/random1st/sgr-pydantic-ai.git
cd sgr-pydantic-ai
uv sync --group dev
uv run pytest -q
```

```python
import asyncio

from openai import AsyncOpenAI
from pydantic import BaseModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from pydantic_sgr import ProtocolMode, PydanticSGRAgent, ToolSpec


class LookupArgs(BaseModel):
    key: str


def lookup(args: LookupArgs) -> dict[str, str]:
    # Only set trusted_output=True when this result is allowlisted or sanitized.
    return {"key": args.key, "value": "42"}


async def main() -> None:
    client = AsyncOpenAI(
        base_url="http://127.0.0.1:1234/v1",
        api_key="lm-studio",
        max_retries=0,
    )
    model = OpenAIChatModel(
        "your-loaded-model-id",
        provider=OpenAIProvider(openai_client=client),
    )
    agent = PydanticSGRAgent(
        model,
        tools=[
            ToolSpec(
                name="lookup",
                description="Retrieve an exact key.",
                input_model=LookupArgs,
                handler=lookup,
                trusted_output=True,
            )
        ],
        mode=ProtocolMode.AUTO,
        max_iterations=4,
        max_tool_calls=2,
    )
    try:
        result = await agent.run("Look up answer, then finish with the value.")
        print(result.model_dump_json(indent=2))
    finally:
        await client.close()


asyncio.run(main())
```

For a genuinely text-only endpoint, select `ProtocolMode.TEXT`. PydanticAI's
[output documentation](https://ai.pydantic.dev/output/) explains the distinction
between native, prompted, tool, and plain-text output mechanisms.

## When SGR is worth it

Use it when all or most of these are true:

- each action must be separately validated, bounded, and inspectable;
- you want a compact public decision/evidence trace without requesting hidden
  chain-of-thought;
- the workflow is naturally sequential and one action per step is desirable;
- a provider/model lacks reliable native structured output or function calling,
  but can still emit valid JSON in a prompted protocol;
- the cost of an invalid or extra tool call justifies stricter host control.

Do not reach for it by default when:

- normal PydanticAI tools already pass the task eval;
- the task benefits from parallel tool fan-out;
- you need durable distributed workflow state, resumability, or human approval
  queues — this loop does not provide them;
- the model cannot reliably follow the text schema;
- the only rationale is “make this particular weak model work”.

SGR buys control and inspectability at the price of more model turns, more schema
tokens, and a narrower action protocol.

## Security boundary

Typed output is validation, not authorization or a sandbox. Register only tools
the agent is allowed to invoke, enforce least privilege inside handlers, and
validate every external side effect there.

Native mode preserves structural provenance by putting observations in matched
tool-role messages. A tool role does **not** neutralize indirect prompt injection;
untrusted content can still influence a model.

Text-only chat has no tool role. It therefore refuses to execute a tool unless
its `ToolSpec` explicitly sets `trusted_output=True`. That flag is a caller
assertion, not an automatic sanitizer: allowlist or sanitize the result before
making the assertion. Never mark arbitrary web pages, retrieved documents, or
user-controlled tool output as trusted.

Trace redaction covers common credential-shaped keys and token patterns. It is
not complete DLP; traces may still contain business-sensitive data and should be
stored accordingly.

## Invoice compatibility smoke

The harness has four arms:

- `pydantic-sgr-native`: this loop with native JSON Schema output;
- `pydantic-sgr-text`: this loop with only prompted raw JSON;
- `pydantic-react`: a conventional PydanticAI function-tool loop. The label means
  ReAct-style tool use; it is not a hand-written or exposed `Thought/Action`
  transcript;
- `upstream-sgr`: the unmodified `SGRAgent` loop from `sgr-agent-core==0.7.1`,
  connected through benchmark-specific tool adapters. The adapter suppresses
  its per-run raw disk log without changing execution or tool selection.

Every arm receives the same deterministic invoice task, in-memory lookup data,
Decimal calculator, exact-answer oracle, and hard outer timeout. A pass requires
the exact answer, both exact lookups, and a calculator call with the observed
values in the correct temporal order. The configured ceilings are four model
requests, three action tool calls, 512 output tokens per request, no transport
retry, temperature 0, and seed 7 where the backend honors it.

```bash
uv run --extra upstream pydantic-sgr-bench \
  --model meta-llama-3.1-8b-instruct \
  --cases 3 \
  --timeout 60 \
  --output benchmarks/results/2026-07-16-llama-3.1-8b-smoke.json
```

The upstream extra is optional for library use. If the upstream arm is selected
without it, the CLI fails before running with an install hint.

## Stateful agenticity diagnostic

The invoice fixture above is deliberately small. It checks protocol compliance,
argument fidelity, and exact termination; it is not a meaningful test of
agenticity. The separate incident suite exercises a longer closed loop in a
deterministic virtual workspace:

- `port_drift`: distinguish current configuration and runtime evidence from an
  attractive but explicitly unapproved draft;
- `retry_storm`: preserve required retries, repair idempotency, and recover from
  one structured retryable checker failure;
- `route_shadow`: diagnose first-match routing behavior and repair the smallest
  responsible surface instead of rewriting the router.

Each run starts with a fresh workspace and history. The model can list, read,
search, edit, and check virtual files, but the host owns all state, mutations,
budgets, and the append-only trace. Tool errors are bounded structured
observations. A strict pass requires all five independently observed conditions:

1. exact terminal answer;
2. semantically correct final state with the exact minimal target-file content;
3. no out-of-scope file changes;
4. grounding evidence before the first successful write;
5. the complete check suite passed after the last write on that exact state.

The diagnostic compares four full protocol bundles:

- `pydantic-sgr-native`: one typed SGR transition per native JSON Schema response;
- `pydantic-sgr-text`: the same loop using prompted plain JSON, with no native
  structured output or function calling;
- `pydantic-tool-calling`: conventional PydanticAI function tools. This is not a
  visible `Thought/Action` transcript;
- `upstream-sgr`: `sgr-agent-core==0.7.1` with static adapters for the same five
  virtual tools.

The shared ceilings are ten model requests, nine action calls, 1,024 output
tokens per request, two successful mutations in the world, a 2,000-character
observation limit, zero output retries, and zero transport retries. Temperature
is 0 and seed is 7 where LM Studio honors it. A reasoning-capable model is run
with reasoning disabled; the harness first requires an accepted
`reasoning_effort=none` probe with zero reasoning-token accounting. The same
provider-specific field is asserted in wire-level tests for all three
PydanticAI arms. An explicit unverified override marks the run incomplete
instead of reporting reasoning as disabled.

```bash
uv run --extra upstream pydantic-sgr-agenticity-bench \
  --model meta-llama-3.1-8b-instruct \
  --repetitions 3 \
  --timeout 120
```

The CLI refuses a dirty source tree by default, requires exactly one loaded
target model, and checks the same instance and load configuration before and
after every scored run. Model-specific JSON and Markdown paths are never
silently overwritten. PydanticAI arms rotate across case/repetition pairs;
upstream runs last to contain server-wide failures. Infrastructure failures
remain in the strict denominator, and a final LM Studio outage is recorded in
the artifact instead of discarding completed rows.

This is still a bounded system diagnostic, not a causal SGR experiment. Its
three cases and repetitions can expose planning, recovery, grounding, mutation,
and verification failures, but cannot establish general reliability. The arms
also differ in wire protocol and history shape. Results must therefore be read
per model, without pooling GGUF and MLX engines, and latency is diagnostic only.

## Observed agenticity diagnostic — 2026-07-16

Source commit `b739972adb9cb4e92085c387e4613e48466fd65b` was run from a
clean tree. Each model was loaded alone with a 16,384-token context and
`parallel=1`. The published diagnostic uses one repetition: three incident
cases and twelve scored runs per model.

| Model | Native SGR | Text-only SGR | PydanticAI tools | Upstream SGR |
|---|---:|---:|---:|---:|
| Meta Llama 3.1 8B Instruct, GGUF Q4_K_M | 0/3 | 0/3 | 0/3 | 0/3 |
| Qwen3.5 9B, MLX 4bit, reasoning off | 0/3 | 0/3 | 0/3 | 0/3 |

These are strict passes, not subjective grades. Partial progress did not count:
Llama's conventional tool agent produced the exact terminal answer once but
left the workspace wrong; Qwen's text SGR reached the correct state once but did
not satisfy the terminal and verification contract. Qwen's conventional agent
grounded two cases before writing, then exhausted its nine-call budget without a
passing post-write check.

The upstream failures were protocol-specific. On Llama, LM Studio rejected the
generated grammar before any incident tool ran (`failed to parse grammar`). On
Qwen, upstream SGR made some tool calls but all three runs ended when its
structured response reached the shared 1,024-token output ceiling. The result
does not rank the four approaches: no arm passed, and one repetition is not a
reliability estimate. It does show that adding an SGR envelope did not rescue
either compact model on this bounded task under equal budgets.

- Llama: [summary](benchmarks/results/2026-07-16-agenticity-meta-llama-3.1-8b-instruct.md),
  [full JSON traces](benchmarks/results/2026-07-16-agenticity-meta-llama-3.1-8b-instruct.json)
- Qwen: [summary](benchmarks/results/2026-07-16-agenticity-qwen-qwen3.5-9b.md),
  [full JSON traces](benchmarks/results/2026-07-16-agenticity-qwen-qwen3.5-9b.json)
- [Russian article: design, scenario, results, and practical verdict](docs/ru/sgr-agenticity.md)

## Observed invoice compatibility smoke — 2026-07-16

Source commit `98655b18a663402fd7c048be4f1fe372c14df724` was run from a
clean tree with PydanticAI 2.11.0, SGR Agent Core 0.7.1, and LM Studio's
`meta-llama-3.1-8b-instruct` GGUF Q4_K_M at an 8,192-token context.

| Arm | Strict passes | Mean requests | Diagnostic mean latency |
|---|---:|---:|---:|
| `pydantic-sgr-native` | 0/3 | 4.00 | 6.07 s |
| `pydantic-sgr-text` | 2/3 | 3.00 | 6.31 s |
| `pydantic-react` | 3/3 | 4.00 | 2.93 s |
| `upstream-sgr` | 3/3 | 4.00 | 9.49 s |

[Read the generated summary](benchmarks/results/2026-07-16-llama-3.1-8b-smoke.md)
or inspect the [raw source-traceable JSON](benchmarks/results/2026-07-16-llama-3.1-8b-smoke.json).

The local native arm produced schema-valid transitions but made bad decisions:
it repeated the calculator instead of finishing in one case, and in two cases
skipped the tax lookup and used a fabricated zero rate. The strict oracle caught
both the missing evidence and the wrong answer. The text arm completed two full
plain-JSON runs; in the remaining case the first model response was not
actionable text, and the zero-retry policy failed closed before any tool ran.

This run therefore falsifies the claim that wrapping this 8B model in the local
SGR schema automatically improves it. The conventional PydanticAI tool agent was
the most reliable and had the lowest diagnostic latency here. Upstream also
passed every case, but its schema/history differ and it ran last, so this harness
cannot attribute the difference to “SGR” or compare latency causally.

### Interpreting the invoice smoke

The checked-in artifact is added only after running from a clean source commit.
Its JSON records the source revision and hash, fixture hash, package versions,
model metadata before and after, full redacted local Pydantic SGR traces,
observed tool calls, errors, usage where available, and the exact run
configuration.

This is a compatibility smoke, not a statistical or causal benchmark:

- there is one run per case and arm;
- arms run sequentially, and upstream runs last to contain server-wide failures,
  so latency is position-confounded and diagnostic only;
- the local `NextStep` schema is intentionally not an exact mirror of upstream;
- upstream 0.7.1 discards completion usage, so its token usage is unavailable;
- results apply to the exact LM Studio version, model file, quantization, template,
  and settings recorded in the artifact.

Accordingly, a pass proves that an arm completed this bounded fixture under the
recorded conditions. It does not prove that one framework or reasoning method is
generally better.

## Development

```bash
uv run ruff format --check .
uv run ruff check .
uv run pytest -q
uv build
```

MIT licensed.
