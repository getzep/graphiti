# Configurable Prompt Library

Specification	Configurable Prompt Library
Category	Graphiti Core
Drafted At	2026-05-12
Authors
Paul Paliychuk

## 1. Overview

Graphiti uses `ChatPromptLibrary` for all prompt construction and supports prompt customization
through `create_prompt_library(overrides)` and `LLMPromptOverrides`. Callers configure the
prompt text on the `LLMRuntime` that they pass to Graphiti (`LLMRuntime(library=...)` or
`LLMRuntime(prompt_overrides=...)`). Graphiti has no separate `prompt_library` parameter. Prompt selection must be deterministic and compatible with the
built-in default prompts in `default_chat_prompt_library`.

All call sites route through `generate_prompt_response` or `resolve_prompt_messages`, which
resolve the prompt through `clients.llm_runtime`. Standalone helper calls without `clients`
use `default_chat_prompt_library`.

This feature does not change the response models, graph schema, LLM client API, embedding
behavior, database drivers, search behavior, or prompt output contracts. It only changes how
prompt message builders are selected.

## 2. Terminology

### 2.1. Prompt Function

A chat prompt builder accepts a context map and returns a ``ChatPrompt`` (typed system + user
messages). Call ``ChatPrompt.as_messages()`` to render transport ``Message`` objects,
including the do-not-escape-unicode note on the system message. The ``ChatPromptFunction``
alias names this builder type.

Pseudocode:

```text
ChatPromptFunction(context: Map<String, Any>) -> ChatPrompt
```

Chat prompt overrides must return ``ChatPrompt``. Returning ``list[Message]`` from a chat
override raises ``TypeError``.

### 2.2. Prompt Group

A prompt group is a named collection of prompt functions for one domain. Examples include
node extraction, edge extraction, node deduplication, edge deduplication, node summaries,
saga summaries, and combined node and edge extraction.

### 2.3. Prompt Library

A prompt library is an object with one attribute per prompt group. Each group exposes the
same prompt function names as the default Graphiti prompt library.

### 2.4. Default Prompt Library

``default_chat_prompt_library`` (an instance of ``DefaultChatPromptLibrary``) is the built-in
default prompt library. The public API uses ``ChatPromptLibrary`` and
``DefaultChatPromptLibrary``.

### 2.5. Prompt Overrides

Prompt overrides are a partial prompt definition supplied by a caller. Overrides replace only
the named prompt functions they contain. All unspecified prompt functions are inherited from
the default prompt library.

### 2.6. Inversion of Control

Inversion of control means Graphiti does not hard-code or globally select the prompt library
inside prompt-consuming code. Instead, the caller supplies a prompt library or prompt overrides
when constructing Graphiti, and Graphiti passes that dependency to the code that needs it.

## 3. Requirements

### 3.1. Instance-Scoped Configuration

Each Graphiti instance has one ``LLMRuntime``, and the runtime has one chat prompt library.
When the caller does not configure a library, the runtime uses ``create_prompt_library()``.
Different Graphiti instances may use different runtimes without affecting each other.

### 3.2. Default Compatibility

When no prompt library is provided, Graphiti must use the same built-in prompt functions and
produce the same prompt messages as it does before this feature.

### 3.3. Partial Override Support

Callers must be able to override one prompt function without redefining every prompt function.
Unspecified prompts must fall back to the built-in default implementation.

### 3.4. Full Library Support

Callers must be able to provide a complete prompt library object. A complete prompt library
must be used directly after validation and must not be merged with defaults.

### 3.5. Prompt Message Wrapping

All configured prompt functions must receive the same prompt message post-processing behavior
as default prompt functions. In particular, system messages must receive Graphiti's
do-not-escape-unicode suffix.

### 3.6. Response Schema Stability

Configurable prompts must not change response schemas. Every custom prompt must still produce
LLM responses compatible with the response model used at that call site.

### 3.7. Prompt Name Stability

The `prompt_name` passed to LLM clients must remain stable. Prompt customization must not
rename telemetry or token-tracking keys.

### 3.8. Default Prompt Library Import

Code that renders a default prompt directly must import ``default_chat_prompt_library``. The
legacy module-level ``prompt_library`` is removed in Graphiti 1.0.

### 3.9. No Global Runtime Mutation

The implementation must not use a global setter or mutate the process-wide default prompt
library to customize a Graphiti instance.

### 3.10. Public API Documentation

The public Graphiti constructor documentation must describe how to pass a prompt library and
how to compose partial prompt overrides with the prompt library helper.

## 4. Public API

### 4.1. Graphiti Constructor

The Graphiti constructor has no prompt parameter. The prompt library is part of the runtime:

```text
Graphiti(
    ...existing parameters...,
    llm_runtime: LLMRuntime | None = None,
)

LLMRuntime(model, *, routes=None, prompt_overrides=None, library=None)
```

Rules:

1. If `library` is not provided, the runtime uses `create_prompt_library()`.
2. If `library` is provided, the runtime validates its shape and uses it.
3. Partial customization is performed with `LLMPromptOverrides`, or by calling
   `create_prompt_library(overrides)` and passing the returned library as `library`.
4. The library is stored as `llm_runtime.library`.

### 4.2. Prompt Library Creation Helper

Graphiti must expose a helper that creates a prompt library from partial overrides:

```text
create_prompt_library(overrides: PromptOverrides | None = None) -> ChatPromptLibrary
```

Rules:

1. When `overrides` is omitted or empty, the helper returns a prompt library equivalent to
   the default prompt library.
2. When overrides are provided, each override replaces the corresponding default prompt
   function.
3. Unknown prompt group names are rejected.
4. Unknown prompt function names inside known groups are rejected.
5. Non-callable override values are rejected.
6. Returned prompt libraries wrap prompt functions with the standard prompt wrapper.

### 4.3. Public Exports

The prompt package must export:

```text
Message
ChatPrompt
SystemMessage
UserMessage
ChatPromptFunction
ChatPromptLibrary
DefaultChatPromptLibrary
PromptGroup
PromptName
PromptOverrides
PromptSpec
create_prompt_library
default_chat_prompt_library
validate_prompt_library
```

`ChatPromptLibrary` is the single prompt customization API.

### 4.4. Complete Prompt Library Objects

A complete prompt library object must expose every default prompt group and every prompt
function in each group. Implementations may be class instances, simple objects, or objects
created by `create_prompt_library`.

### 4.5. Partial Override Shape

Prompt overrides are a nested map:

```text
PromptOverrides = Map<PromptGroupName, Map<PromptFunctionName, ChatPromptFunction>>
```

Example:

```text
custom_prompts = create_prompt_library({
    "extract_nodes": {
        "extract_message": custom_extract_message,
    },
})

runtime = LLMRuntime(model=openai.model("gpt-6-luna"), library=custom_prompts)
graphiti = Graphiti(graph_driver=driver, llm_runtime=runtime)
```

## 5. Prompt Library Model

### 5.1. Default Prompt Groups

The prompt library must contain these prompt groups:

1. `extract_nodes`
2. `dedupe_nodes`
3. `extract_edges`
4. `extract_nodes_and_edges`
5. `dedupe_edges`
6. `summarize_nodes`
7. `summarize_sagas`
8. `classify_entity_subtype`
9. `classify_edge_subtype`

### 5.2. Prompt Functions By Group

The prompt library must contain these prompt functions:

```text
extract_nodes:
  extract_message
  extract_json
  extract_text
  extract_attributes
  extract_summaries_batch
  extract_entity_summaries_from_episodes

dedupe_nodes:
  nodes

extract_edges:
  edge
  extract_attributes
  extract_timestamps
  extract_timestamps_batch

extract_nodes_and_edges:
  extract_message

dedupe_edges:
  resolve_edge

summarize_nodes:
  summarize_pair
  summary_description

summarize_sagas:
  summarize_saga

classify_entity_subtype:
  classify

classify_edge_subtype:
  classify
```

For ``extract_edges.extract_timestamps_batch``, each input fact has a zero-based
``fact_index`` local to the batch. Copy it to the matching timestamp row even when both
dates are null. Indexed rows can arrive out of order. Omitted facts remain eligible for
individual timestamp extraction during edge resolution.

Older overrides can still return one unindexed row per fact in input order. A missing or
extra unindexed row makes that ordering ambiguous. Graphiti retries the batch in that case,
as well as for mixed, duplicate or out-of-range indices.

### 5.3. Default Chat Prompt Library

``DefaultChatPromptLibrary`` is the canonical source for the default prompt functions.
``default_chat_prompt_library`` is the shared instance of this class. Graphiti does not keep
a separate implementation map or a versioned prompt registry.

### 5.4. Prompt Message Rendering

Every prompt function returns a ``ChatPrompt``. ``ChatPrompt.as_messages()`` converts the
prompt to ``list[Message]`` and appends the do-not-escape-unicode suffix to the system message.

Pseudocode:

```text
function as_messages(prompt):
    system = prompt.system + DO_NOT_ESCAPE_UNICODE
    return [Message("system", system), Message("user", prompt.user)]
```

### 5.5. Validation

Graphiti must validate complete prompt libraries before storing them. The prompt library
creation helper must validate overrides before returning a composed prompt library.

For complete prompt libraries, validation must check:

1. Every required group exists.
2. Every required prompt function exists in every group.
3. Every prompt function is callable.

For prompt overrides, validation must check:

1. Every override group is a known group.
2. Every override function name is known in that group.
3. Every override value is callable.

Validation failures must raise `ValueError` with a message that names the invalid group or
function.

## 6. Runtime Dependency Flow

### 6.1. Graphiti Client State

Graphiti stores the runtime in two places:

```text
self.llm_runtime
self.clients.llm_runtime
```

The prompt library is ``llm_runtime.library``. Graphiti has no ``prompt_library`` field.

### 6.2. GraphitiClients

The Graphiti client dependency bundle must include the runtime:

```text
GraphitiClients:
    driver
    embedder
    cross_encoder
    tracer
    llm_runtime: required
    llm_client: read-only alias of llm_runtime.client
```

### 6.3. Runtime Access Rule

Prompt-consuming call sites pass the prompt name, the context, and the optional ``clients``
bundle to ``generate_prompt_response``. The helper resolves the prompt builder in this order:

1. The ``llm_runtime`` on ``clients``.
2. ``default_chat_prompt_library``, for a standalone helper call without ``clients``.

``GraphitiClients.complete_prompt`` always calls ``LLMRuntime.complete``.

## 7. Required Refactoring

### 7.1. Graphiti Constructor

The Graphiti constructor must:

1. Accept `llm_runtime` as the only LLM parameter.
2. Make a default runtime with `OpenAIClient` when `llm_runtime` is not provided.
3. Store the runtime on `self.llm_runtime` and add it to `GraphitiClients`.
4. Document the parameter in the constructor docstring.

### 7.2. Graphiti Direct Prompt Calls

Graphiti methods that build prompts must use ``generate_prompt_response``.

The saga summary flow passes the prompt name and the ``clients`` bundle:

```text
generate_prompt_response(
    self.llm_client,
    "summarize_sagas.summarize_saga",
    context,
    clients=self.clients,
)
```

### 7.3. Maintenance Operations

Node, edge, combined extraction, community, subtype classification, and bulk maintenance
operations pass the prompt name and the optional ``clients`` bundle to
``generate_prompt_response``. Nested helper calls pass ``clients`` onward. Community
operations keep their existing positional arguments and accept ``clients`` as an optional
keyword-only parameter.

### 7.8. MCP Server Adoption

The MCP server may continue constructing Graphiti without prompt configuration. This preserves
current behavior.

If the MCP server later exposes prompt configuration, it must pass the prompt configuration
on the `LLMRuntime` that it gives to the Graphiti constructor. It must not mutate the module-level default prompt library.

### 7.9. Graph Service Adoption

The graph service may continue constructing Graphiti without prompt configuration. This
preserves current behavior.

If service-level prompt configuration is added later, it must pass the prompt configuration
on the `LLMRuntime` that it gives to the Graphiti constructor. It must not mutate the module-level default prompt library.

### 7.10. Eval Prompts

The library does not contain eval prompts. The evaluation harness in ``tests/evals/`` defines
its own evaluation prompt.

## 8. Error Handling

### 8.1. Unknown Override Group

If prompt overrides include an unknown group, `create_prompt_library` must raise `ValueError`.

Error message format:

```text
Unknown prompt group: <group>
```

### 8.2. Unknown Override Function

If prompt overrides include an unknown function in a known group, `create_prompt_library` must
raise `ValueError`.

Error message format:

```text
Unknown prompt function for group <group>: <function>
```

### 8.3. Non-Callable Override

If prompt overrides include a non-callable value, `create_prompt_library` must raise
`ValueError`.

Error message format:

```text
Prompt override must be callable: <group>.<function>
```

### 8.4. Incomplete Complete Library

If a complete prompt library is missing a required group or function, Graphiti must raise
`ValueError`.

Error message formats:

```text
Prompt library missing group: <group>
Prompt library missing function: <group>.<function>
Prompt library function must be callable: <group>.<function>
```

## 9. Compatibility

### 9.1. Existing Constructors

Graphiti 1.0 removes the `llm_client` and `prompt_library` constructor parameters. A caller
passes an `LLMRuntime` instead. A constructor call without LLM configuration continues to work
and uses the default OpenAI runtime.

### 9.2. Removed Prompt Imports

Graphiti 1.0 removes the legacy versioned prompt library. These names are not available:

```text
graphiti_core.prompts.prompt_library
graphiti_core.prompts.PromptFunction
graphiti_core.prompts.PromptVersion
graphiti_core.prompts.lib.PromptLibrary
graphiti_core.prompts.lib.PromptLibraryImpl
graphiti_core.prompts.lib.PROMPT_LIBRARY_IMPL
graphiti_core.prompts.lib.VersionWrapper
graphiti_core.prompts.lib.PromptTypeWrapper
graphiti_core.prompts.lib.PromptLibraryWrapper
graphiti_core.prompts.eval
```

Use ``default_chat_prompt_library`` or ``create_prompt_library(overrides)`` instead.

### 9.3. Existing Prompt Names

Existing `prompt_name` strings passed to `generate_response` must not change.

### 9.4. Existing Tests

Tests that replace a default prompt function patch ``default_chat_prompt_library``. Call
sites resolve the builder at call time, so the patch takes effect.

### 9.5. Type Checking

The prompt library protocol and override types must be exported so downstream users can type
custom prompt libraries. The implementation must pass existing type checks.

## 10. Documentation

### 10.1. Constructor Documentation

The Graphiti constructor docstring must document:

1. `llm_runtime`
2. Default behavior
3. Where the prompt text is configured (`LLMRuntime`)

### 10.2. README Documentation

The README must include a configurable prompts example showing:

1. A custom prompt function.
2. Partial override construction with `LLMPromptOverrides` or `create_prompt_library`.
3. Passing the runtime to the Graphiti constructor.
4. A note that prompt outputs must match the expected response model.

### 10.3. API Export Documentation

The prompt package documentation must list the public prompt customization exports.

## 11. Implementation Algorithm

### 11.1. Create Prompt Library From Overrides

Pseudocode:

```text
function create_prompt_library(overrides = null):
    base = DefaultChatPromptLibrary()

    if overrides is null or overrides is empty:
        return base

    for group_name, group_overrides in overrides:
        if group_name not in PROMPT_GROUPS:
            raise ValueError("Unknown prompt group: " + group_name)

        for function_name, function in group_overrides:
            if function_name not in PROMPT_GROUPS[group_name]:
                raise ValueError(
                    "Unknown prompt function for group " + group_name + ": " + function_name
                )

            if not callable(function):
                raise ValueError(
                    "Prompt override must be callable: " + group_name + "." + function_name
                )

            validate_chat_prompt_function(function)

    return ComposedChatPromptLibrary(base, overrides)
```

### 11.2. Resolve Runtime Prompt Library

Pseudocode:

```text
function resolve_runtime_library(library):
    if library is not null:
        validate_prompt_library(library)
        return library

    return create_prompt_library()
```

### 11.3. Validate Complete Prompt Library

Pseudocode:

```text
function validate_prompt_library(library):
    for group_name, function_names in PROMPT_GROUPS:
        if not has_attribute(library, group_name):
            raise ValueError("Prompt library missing group: " + group_name)

        group = get_attribute(library, group_name)

        for function_name in function_names:
            if not has_attribute(group, function_name):
                raise ValueError(
                    "Prompt library missing function: " + group_name + "." + function_name
                )

            function = get_attribute(group, function_name)
            if not callable(function):
                raise ValueError(
                    "Prompt library function must be callable: "
                    + group_name
                    + "."
                    + function_name
                )
```

## 12. Acceptance Criteria

### 12.1. Default Behavior Acceptance

A Graphiti instance created without prompt configuration uses the built-in default prompts.

### 12.2. Partial Override Acceptance

A Graphiti instance created with a prompt library composed from a partial override uses the
custom prompt only for the specified group and function, and uses defaults for every other
prompt.

### 12.3. Complete Library Acceptance

A Graphiti instance created with a complete prompt library uses that library for every runtime
prompt call.

### 12.4. Instance Isolation Acceptance

Two Graphiti instances with different prompt libraries can generate prompts concurrently
without cross-contamination.

### 12.5. Runtime Coverage Acceptance

Every runtime prompt call in Graphiti core uses the instance prompt library when one is
configured, and ``default_chat_prompt_library`` otherwise.

### 12.6. Backward Compatibility Acceptance

Existing constructor calls continue to work. Section 9.2 lists the removed imports.

### 12.7. Validation Acceptance

Invalid prompt libraries and invalid overrides fail during construction or helper invocation
with deterministic `ValueError` messages.

### 12.8. Documentation Acceptance

Constructor and README documentation explain custom prompt configuration and schema
compatibility requirements.
