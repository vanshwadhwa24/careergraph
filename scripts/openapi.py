"""Check in the OpenAPI schema and write API.md from it.

    python -m scripts.openapi

The schema is the source of truth: API.md is generated, never hand-edited, so a
documented endpoint is one the app actually serves. A test asserts the checked-in
schema still matches the app, which is what stops the two drifting.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.main import app

ROOT = Path(__file__).parent.parent
SCHEMA_PATH = ROOT / "openapi.json"
DOCS_PATH = ROOT / "API.md"

EXAMPLES = {
    ("post", "/auth/register"): '{"email":"you@example.com","password":"password123"}',
    ("post", "/auth/token"): '{"email":"you@example.com","password":"password123"}',
    ("get", "/jobs/search"): None,
    ("get", "/jobs/compare"): None,
    ("get", "/jobs/saved"): None,
    ("get", "/jobs/{job_id}"): None,
    ("post", "/jobs/{job_id}/save"): '{"note":"worth a look"}',
    ("post", "/jobs/{job_id}/dismiss"): '{"reason":"not remote"}',
    ("post", "/jobs/{job_id}/events"): '{"kind":"click","idempotency_key":"click-1"}',
    ("post", "/conversations"): '{"title":"remote python roles"}',
    ("post", "/conversations/{conversation_id}/messages"): '{"message":"remote python backend roles"}',
    ("post", "/admin/ingest"): '{"limit":50,"full":false}',
    ("post", "/admin/dedupe"): '{"dry_run":true}',
    ("post", "/admin/jobs/{job_id}/merge"): '{"into":"<other job id>"}',
}


def render(schema: dict) -> str:
    lines = [
        "# API",
        "",
        "Generated from `openapi.json` by `python -m scripts.openapi`. Do not edit by hand.",
        "",
        "Every endpoint that returns an error answers with `application/problem+json` "
        "carrying `code`, `detail` and `request_id`, and every response carries an "
        "`x-request-id` header. Requests are rate limited per bearer token.",
        "",
        "```bash",
        'TOKEN=$(curl -s -X POST localhost:8000/auth/token -H "content-type: application/json" \\',
        '  -d \'{"email":"you@example.com","password":"password123"}\' | jq -r .access_token)',
        "```",
        "",
    ]
    for path, operations in sorted(schema.get("paths", {}).items()):
        for method, operation in sorted(operations.items()):
            summary = operation.get("summary") or operation.get("operationId", "")
            lines.append(f"## {method.upper()} {path}")
            lines.append("")
            if summary:
                lines.append(summary)
                lines.append("")
            params = [
                parameter
                for parameter in operation.get("parameters", [])
                if parameter.get("in") in {"query", "header", "path"}
            ]
            if params:
                lines.append("Parameters:")
                lines.append("")
                for parameter in params:
                    required = "required" if parameter.get("required") else "optional"
                    lines.append(f"- `{parameter['name']}` ({parameter['in']}, {required})")
                lines.append("")
            body = EXAMPLES.get((method, path))
            lines.append("```bash")
            lines.append(f'curl -s -X {method.upper()} "localhost:8000{path}" \\')
            lines.append('  -H "authorization: Bearer $TOKEN" \\')
            if body:
                lines.append('  -H "content-type: application/json" \\')
                lines.append(f"  -d '{body}'")
            else:
                lines[-1] = lines[-1].rstrip(" \\")
            lines.append("```")
            lines.append("")
    return "\n".join(lines)


def main() -> None:
    schema = app.openapi()
    SCHEMA_PATH.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n")
    DOCS_PATH.write_text(render(schema))
    print(f"wrote {SCHEMA_PATH.name} ({len(schema['paths'])} paths) and {DOCS_PATH.name}")


if __name__ == "__main__":
    main()
