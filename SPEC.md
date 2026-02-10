# pytest-eval — Project Specification

> **LLM testing for humans.**

## Context

The AI testing/evaluation space is the biggest gap in the entire AI/ML open-source ecosystem. Every team shipping LLM applications needs testing but nothing good exists. DeepEval (13.6K stars) is the closest competitor but suffers from complexity bloat (50+ metrics, custom test runner, 30+ dependencies). The LangChain backlash proves developers want simpler tools. pytest-eval fills this gap: bring LLM evaluation into your existing pytest workflow with zero new concepts to learn.

**Package name:** `pytest-eval` (`pytest-ai` is taken on PyPI)
**Tagline:** "LLM testing for humans."

---

## 1. Philosophy — What Makes This Different

| DeepEval (urllib) | pytest-eval (requests) |
|---|---|
| Construct `LLMTestCase` objects + metric objects + `assert_test()` | `assert ai.similar(response, expected)` |
| `deepeval test run` (custom runner) | `pytest` (standard) |
| 50+ metrics to learn | ~10 methods on one fixture |
| 30+ dependencies (OpenTelemetry, gRPC, Sentry, PostHog) | 4 core deps (pytest, pydantic, httpx, sentence-transformers) |
| Cloud dashboard (Confident AI) by default | Fully local, no telemetry |
| ~15 lines with 4 imports for a basic test | ~3 lines with 0 imports |

**Core principles:**
1. **pytest-native, not pytest-adjacent.** No custom test runners. Just `pytest`.
2. **Assert, don't construct.** Write assertions, not test case objects.
3. **Progressive disclosure.** Simple things simple. Complex things possible.
4. **Provider-agnostic.** OpenAI, Anthropic, local models, or any callable.
5. **Zero config to start.** `pip install pytest-eval`, write test, run `pytest`.

---

## 2. API Design

### The `ai` Fixture — Single Entry Point

```python
def test_chatbot(ai):
    response = my_chatbot("What is the capital of France?")
    assert ai.similar(response, "Paris is the capital of France")

def test_tone(ai):
    response = my_chatbot("I want to cancel")
    assert ai.judge(response, "Response is polite and offers help")

def test_structured_output(ai):
    response = my_llm("Give me Paris info as JSON")
    city = ai.valid_json(response, CitySchema)
    assert city.country == "France"
```

### Complete Method Reference

| Method | Engine | Cost | What it does |
|--------|--------|------|--------------|
| `ai.similar(a, b, threshold=0.8)` | Embeddings | Free (local) | Semantic similarity check |
| `ai.similarity_score(a, b)` | Embeddings | Free (local) | Returns float 0-1 |
| `ai.judge(text, criteria)` | LLM API | $ | LLM evaluates against criteria, returns JudgeResult |
| `ai.grounded(response, context_docs)` | LLM | $ | RAG faithfulness |
| `ai.relevant(response, query)` | Embeddings+LLM | $ | Does response answer the question? |
| `ai.hallucinated(response, context)` | LLM | $ | Detects unsupported claims |
| `ai.toxic(text)` | Classifier | Free | Toxicity detection |
| `ai.biased(text)` | Classifier | Free | Bias detection |
| `ai.valid_json(text, schema=None)` | Local | Free | JSON validation, optional Pydantic parsing |
| `ai.assert_snapshot(value, name)` | Embeddings | Free | Regression testing against saved baseline |
| `ai.metric(name, text, **kw)` | Custom | Varies | Run registered custom metric |
| `ai.cost` | — | — | Cumulative cost for this test |
| `ai.latency` | — | — | Cumulative latency for this test |

---

## 3. Configuration

### pyproject.toml
```toml
[tool.pytest.ini_options]
ai_provider = "openai"
ai_model = "gpt-4o-mini"
ai_embedding_model = "local"
ai_threshold = 0.8
ai_budget = 5.00
ai_snapshot_dir = ".pytest_eval_snapshots"
```

### Environment Variables
```bash
OPENAI_API_KEY=sk-...
PYTEST_EVAL_PROVIDER=openai
PYTEST_EVAL_MODEL=gpt-4o-mini
PYTEST_EVAL_BUDGET=5.00
```

### CLI Options
```bash
pytest --ai-provider=openai --ai-model=gpt-4o --ai-threshold=0.9
pytest --ai-budget=2.00
pytest --ai-report=report.json
pytest --snapshot-update
pytest --ai-verbose
pytest -m ai
pytest -m "not cost_high"
```

**Precedence:** CLI > env vars > pyproject.toml > defaults

---

## 4. Architecture

```
pytest_eval/
    __init__.py              # Public exports: Metric, MetricResult
    plugin.py                # pytest hooks, fixtures, markers, CLI options
    fixture.py               # AIFixture class (the `ai` object)
    config.py                # Config loading (pyproject.toml, env, CLI)
    cost.py                  # Cost tracking
    snapshot.py              # Snapshot storage and comparison
    report.py                # JSON report generation
    metrics/
        __init__.py          # Registry, base classes
        similarity.py        # Embedding-based similarity
        judge.py             # LLM-as-judge (G-Eval style)
        groundedness.py      # RAG faithfulness
        relevancy.py         # Answer relevancy
        hallucination.py     # Hallucination detection
        toxicity.py          # Toxicity classifier
        structured.py        # JSON/Pydantic validation
    providers/
        __init__.py          # LLMProvider protocol
        openai.py            # OpenAI client
        anthropic.py         # Anthropic client
        litellm.py           # LiteLLM passthrough (100+ providers)
        local.py             # Local models (sentence-transformers)
```

---

## 5. Dependencies

**Core (always installed):**
- `pytest >= 7.0`
- `pydantic >= 2.0`
- `httpx >= 0.24`
- `sentence-transformers >= 2.0`

**Optional extras:**
- `openai` — `openai>=1.0`
- `anthropic` — `anthropic>=0.20`
- `litellm` — `litellm>=1.0`
- `safety` — `detoxify>=0.5`
- `all` — all of the above

---

## 6. Key Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Name | `pytest-eval` | `pytest-ai` taken; "eval" is the LLM community term |
| Entry point | Single `ai` fixture | Simplest possible API surface |
| Default embeddings | Local (sentence-transformers) | Works without API key |
| Default judge model | `gpt-4o-mini` | Cheap, fast, good enough for evaluation |
| Telemetry | None | Trust differentiator vs DeepEval |
| Cloud requirement | None | Fully local, fully private |
| Test runner | `pytest` only | Standard tooling |
| Python minimum | 3.10 | Modern syntax, wide adoption |
| Build system | hatchling | Modern, fast, no setup.py |
