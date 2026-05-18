# schola-gemma-runtime

`schola-gemma-runtime` is a small, pure-Python package for Gemma/Ollama-backed runtime intelligence over crawled funder website pages.

It focuses on one job: turn noisy page snapshots into structured funding-opportunity judgments and extracted records without coupling the LLM-facing code to a specific crawler or database.

All runtime-intelligence results in the package are based on successful Gemma calls through Ollama. Heuristic helpers in the package only prepare inputs, route work, or detect likely translation needs; they do not emit final classification, extraction, translation, or sitemap-selection results on their own.

## What It Does

- Classifies a page as a funder profile, opportunity detail, opportunity index, not-opportunity page, or uncertain page.
- Extracts structured opportunity data from unstructured HTML, PDF, or document text.
- Pulls eligibility criteria, deadlines, award amounts, application instructions, and contact details out of messy prose.
- Translates non-English excerpts when needed before classification.
- Preserves structured runtime failures so timeouts and other transport issues are inspectable.

## Package Layout

This directory is the intended root of the standalone open-source Gemma component.

The package contains:

- `runtime_intelligence/intelligence.py` for orchestration
- `runtime_intelligence/llm.py` for prompt shaping and Ollama transport
- `runtime_intelligence/policy.py` for heuristic support around Gemma calls
- `runtime_intelligence/translation.py` for translation and locale handling
- `runtime_intelligence/models.py` for crawler-independent dataclasses
- `runtime_intelligence/prompt_templates.py` and `runtime_intelligence/prompts/*.md` for prompt contracts

## Installation

The deterministic example scripts in `examples/` run directly from a fresh checkout. They simulate Gemma/Ollama responses with mocks so packaging and example output can be validated without a live Ollama server. They are smoke-test examples, not live runtime-intelligence runs.

Install the package when you want to integrate it into another project or use the APIs interactively:

```bash
pip install -e .
```

## Runnable Examples

From the `gemma/` root, any of these commands works out of the box:

```bash
python examples/classification_demo.py
python examples/eligibility_extraction_demo.py
python examples/translation_review_demo.py
python examples/demo_gemma_runtime.py
```

`demo_gemma_runtime.py` prints all three capabilities in one pass. The focused scripts each show one capability with deterministic mocked responses.

## Live Sitemap Review

From a fresh clone in `gemma/`, you can point the package at a real sitemap URL and get back selected URLs plus page classification results as JSON.

Ollama is required for this live workflow. The Python entrypoints in this package invoke Ollama in order to use Gemma model(s), so `ollama serve` must already be running and the relevant Gemma model must already be pulled. A typical setup is:

```bash
ollama serve
ollama pull gemma4:e2b
```

Then run the package directly from the source tree:

```bash
python -m runtime_intelligence sitemap https://example.org/sitemap.xml --homepage-url https://example.org --funder-name "Example Foundation"
```

After installation, the console script exposes the same command:

```bash
schola-gemma-runtime sitemap https://example.org/sitemap.xml --homepage-url https://example.org --funder-name "Example Foundation"
```

What the command does:

- Fetches the sitemap and any child sitemaps on the same site.
- Uses heuristic URL scoring only to rank sitemap entries before asking Gemma which URLs to keep.
- Fetches the selected pages and runs the normal page-classification flow.
- Prints JSON containing the ranked sitemap URLs, selected URLs, page assessments, and any runtime issues.

If you omit `--homepage-url`, the CLI uses the origin of the sitemap URL. If you omit `--funder-name`, it falls back to the sitemap host name.

## Pipe Your Own Content

Yes. Users can pipe raw HTML or plain text into the runtime for live classification or structured extraction.

After installation, use the console script:

```bash
cat saved-page.html | schola-gemma-runtime classify --stdin-format html --url https://example.org/programs/open-call --funder-name "Example Foundation" --homepage-url https://example.org
cat saved-page.txt | schola-gemma-runtime extract --stdin-format text --url https://example.org/files/open-call.txt --funder-name "Example Foundation" --homepage-url https://example.org
```

From the `gemma/` source tree, the same interface is available without installation via `python -m`:

```bash
cat saved-page.html | python -m runtime_intelligence classify --stdin-format html --url https://example.org/programs/open-call --funder-name "Example Foundation"
cat saved-page.txt | python -m runtime_intelligence extract --stdin-format text --url https://example.org/files/open-call.txt --funder-name "Example Foundation"
```

PowerShell equivalents:

```powershell
Get-Content .\saved-page.html -Raw | python -m runtime_intelligence classify --stdin-format html --url https://example.org/programs/open-call --funder-name "Example Foundation"
Get-Content .\saved-page.txt -Raw | python -m runtime_intelligence extract --stdin-format text --url https://example.org/files/open-call.txt --funder-name "Example Foundation"
```

Notes:

- `--stdin-format auto` is the default and detects obvious HTML automatically.
- `classify` prints a full page assessment JSON object.
- `extract` prints a JSON object with `opportunities` and any structured `runtime_issues`.
- For HTML input, the CLI extracts visible text, title, meta description, and anchor links before calling Gemma.
- Successful `classify`, `extract`, `translate_excerpt(...)`, and `sitemap` results all depend on successful Ollama responses from the configured Gemma model.

## Direct API Usage

For real integration after installing the package and making the configured Gemma model available through Ollama, wire the runtime like this:

```python
from runtime_intelligence import (
    IntelligenceFunderContext,
    IntelligenceHooks,
    IntelligencePageDocument,
    IntelligenceRuntimeConfig,
    classify_page,
)


context = IntelligenceFunderContext(
    funder_name="Example Foundation",
    homepage_url="https://example.org",
    funder_type="foundation",
    country_code="ke",
)

document = IntelligencePageDocument(
    requested_url="https://example.org/programs/climate-grant",
    final_url="https://example.org/programs/climate-grant",
    normalized_url="https://example.org/programs/climate-grant",
    discovered_from_url="https://example.org/programs",
    depth=1,
    status_code=200,
    content_type="text/html",
    fetch_error=None,
    title="Climate Grant 2026",
    meta_description="Up to USD 75,000 for East African climate resilience pilots.",
    text="Applications close on 30 September 2026. Grants of up to USD 75,000 are available. Apply through the online portal.",
)

runtime = IntelligenceRuntimeConfig(
    page_char_limit=12_000,
    model="gemma4:e2b",
    ollama_url="http://127.0.0.1:11434/api/generate",
    timeout=15.0,
    keep_alive="30m",
    context_tokens=8192,
)

hooks = IntelligenceHooks(
    fast_path_assessment=lambda context, document: None,
    language_hint_for_country=lambda country_code: None,
    page_needs_translation=lambda context, document: False,
    translate_excerpt=lambda *args, **kwargs: None,
    should_confirm_opportunity_candidate=lambda context, document: True,
    should_confirm_profile_candidate=lambda context, document, existing_profile, opportunity_confirmed: False,
    should_retry_classification_with_short_prompt=lambda context, document, exc: False,
    classification_error_is_timeout=lambda exc: False,
    normalize_url=lambda url: url.rstrip("/"),
    normalize_opportunity_type_value=lambda value: None,
    has_extractable_funding_opportunity_evidence=lambda item, url: True,
    postprocess_opportunity_assessment=lambda context, document, assessment: None,
)

assessment = classify_page(context, document, runtime, hooks)
```

This direct API example assumes the configured Ollama endpoint is reachable and serving the selected model. The package does not emit successful runtime-intelligence results for readable input unless the relevant Gemma/Ollama call succeeds.

## Capability Examples

### Classification

Input excerpt:

```text
Early Career Climate Grant 2026

Applicants must be nonprofit organizations or public universities based in Kenya, Uganda, or Tanzania with at least three years of audited operations.
Applications close on 30 September 2026.
Grants of up to USD 75,000 are available.
Apply through the online grants portal with a concept note and audited accounts.
```

Representative result:

```json
{
  "page_label": "opportunity_detail",
  "confidence": 0.94,
  "reason": "The page provides a live application route, deadline, funding amount, and eligibility criteria.",
  "opportunities": [
    {
      "title": "Early Career Climate Grant 2026",
      "status": "open",
      "due_date": "2026-09-30",
      "amount_text": "Up to USD 75,000",
      "eligibility_requirements": "Applicants must be nonprofit organizations or public universities based in Kenya, Uganda, or Tanzania with at least three years of audited operations.",
      "application_url": "https://example.org/programs/early-career-climate-grant/apply"
    }
  ]
}
```

### Eligibility Extraction from Unstructured Text

Input excerpt:

```text
Climate Innovation Fellows 2026

Lead applicants must be nonprofit organizations, public universities, or hospital-based research centers located in Kenya, Uganda, Tanzania, or Rwanda.
The lead institution must have operated for at least three years and submit audited financial statements.
Awards range from USD 25,000 to USD 75,000.
Full proposals are due 15 October 2026 at 17:00 EAT.
Submit a concept note, budget, and institutional letter of support through the online portal.
```

Representative extraction result:

```json
{
  "opportunities": [
    {
      "title": "Climate Innovation Fellows 2026",
      "type": "fellowship",
      "due_date": "2026-10-15",
      "amount_min": 25000,
      "amount_max": 75000,
      "eligibility_requirements": "Lead applicants must be nonprofit organizations, public universities, or hospital-based research centers located in Kenya, Uganda, Tanzania, or Rwanda; the lead institution must have operated for at least three years and submit audited financial statements.",
      "application_url": "https://apply.example.org/fellows"
    }
  ]
}
```

### Translation-Assisted Review

Input excerpt:

```text
Convocatoria de ayudas para investigación biomédica 2026.
Plazo de solicitud: 15 de octubre de 2026.
Podrán solicitarla universidades públicas y entidades sin ánimo de lucro.
La solicitud se presentará a través del portal en línea.
```

Expected behavior:

- `page_needs_translation(...)` flags the page for translation.
- URL language hints such as `/es/` can still trigger translation when country metadata is unavailable.
- `translate_excerpt(...)` supplies a concise English rendering to the classifier prompt.
- If translation fails or times out, the caller gets structured `translation_error` metadata instead of a crash.

## Development

Run the package-focused tests with:

```bash
python -m unittest discover -s tests -p "test_*.py"
```

## License

This package is licensed under Creative Commons Attribution 4.0 International (CC-BY-4.0). See `LICENSE`.
