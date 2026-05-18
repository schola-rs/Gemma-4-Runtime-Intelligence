from __future__ import annotations

import io
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from runtime_intelligence.cli import main


class PackageRuntimeCliTests(unittest.TestCase):
    def test_classify_command_uses_gemma_for_low_signal_page(self) -> None:
        raw_response = {
            "is_funding_opportunity_page": False,
            "page_label": "not_opportunity",
            "confidence": 0.84,
            "reason": "The page is a generic overview without a concrete funding cycle.",
            "opportunities": [],
        }
        stdout = io.StringIO()

        with (
            patch("sys.stdin", io.StringIO("Readable page without deadline, application route, or award amount.")),
            patch("sys.stdout", stdout),
            patch("runtime_intelligence.intelligence.ollama_json", return_value=raw_response) as mock_ollama_json,
        ):
            exit_code = main(
                [
                    "classify",
                    "--stdin-format",
                    "text",
                    "--url",
                    "https://example.org/programs",
                    "--funder-name",
                    "Example Foundation",
                    "--homepage-url",
                    "https://example.org",
                ]
            )

        payload = json.loads(stdout.getvalue())
        self.assertEqual(exit_code, 0)
        self.assertGreaterEqual(mock_ollama_json.call_count, 1)
        self.assertEqual(payload["page_label"], "not_opportunity")

    def test_sitemap_command_reviews_live_sitemap_urls(self) -> None:
        class FakeHeaders(dict):
            def get_content_charset(self) -> str:
                return "utf-8"

            def get_content_type(self) -> str:
                return (self.get("Content-Type") or "text/plain").split(";", 1)[0]

        class FakeResponse:
            def __init__(self, *, url: str, body: str, content_type: str, status: int = 200) -> None:
                self._url = url
                self._body = body.encode("utf-8")
                self.status = status
                self.headers = FakeHeaders({"Content-Type": content_type})

            def __enter__(self) -> "FakeResponse":
                return self

            def __exit__(self, *_args: object) -> None:
                return None

            def geturl(self) -> str:
                return self._url

            def read(self, _limit: int = -1) -> bytes:
                return self._body

        sitemap_xml = """
        <urlset>
          <url>
            <loc>https://example.org/aide</loc>
            <title>Aide aux chercheurs</title>
          </url>
          <url>
            <loc>https://example.org/about</loc>
            <title>About the organization</title>
          </url>
        </urlset>
        """
        page_html = """
        <html>
          <head>
            <title>Aide aux chercheurs 2026</title>
            <meta name="description" content="Funding call for university researchers." />
          </head>
          <body>
            <h1>Aide aux chercheurs 2026</h1>
            <p>Applications close on 15 October 2026.</p>
            <p>Funding of up to EUR 50,000 is available.</p>
            <a href="/apply">Apply now</a>
          </body>
        </html>
        """
        classification_response = {
            "is_funding_opportunity_page": True,
            "page_label": "opportunity_detail",
            "confidence": 0.93,
            "reason": "The page includes a deadline, funding amount, and application action.",
            "opportunities": [
                {
                    "title": "Aide aux chercheurs 2026",
                    "url": "https://example.org/aide",
                    "status": "open",
                    "due_date": "2026-10-15",
                    "application_url": "https://example.org/apply",
                }
            ],
        }
        stdout = io.StringIO()

        def fake_urlopen(request: object, timeout: float = 0) -> FakeResponse:
            url = request.full_url  # type: ignore[attr-defined]
            if url.endswith("/sitemap.xml"):
                return FakeResponse(url="https://example.org/sitemap.xml", body=sitemap_xml, content_type="application/xml")
            if url.endswith("/aide"):
                return FakeResponse(url="https://example.org/aide", body=page_html, content_type="text/html")
            raise AssertionError(f"Unexpected URL fetched: {url}")

        with (
            patch("sys.stdout", stdout),
            patch("runtime_intelligence.cli.urlopen", side_effect=fake_urlopen),
            patch(
                "runtime_intelligence.cli.ollama_json",
                side_effect=[{"ok": True}, {"urls": ["https://example.org/aide"], "reason": "The French title suggests a live funding page."}],
            ),
            patch("runtime_intelligence.intelligence.ollama_json", return_value=classification_response),
        ):
            exit_code = main(
                [
                    "sitemap",
                    "https://example.org/sitemap.xml",
                    "--homepage-url",
                    "https://example.org",
                    "--funder-name",
                    "Example Foundation",
                    "--country-code",
                    "FR",
                    "--review-limit",
                    "1",
                ]
            )

        payload = json.loads(stdout.getvalue())
        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["selection_method"], "gemma")
        self.assertEqual(payload["selected_urls"][0]["url"], "https://example.org/aide")
        self.assertEqual(payload["page_assessments"][0]["assessment"]["page_label"], "opportunity_detail")
        self.assertEqual(payload["page_assessments"][0]["assessment"]["opportunities"][0]["title"], "Aide aux chercheurs 2026")

    def test_sitemap_command_does_not_select_urls_without_gemma_selection(self) -> None:
        class FakeHeaders(dict):
            def get_content_charset(self) -> str:
                return "utf-8"

            def get_content_type(self) -> str:
                return (self.get("Content-Type") or "text/plain").split(";", 1)[0]

        class FakeResponse:
            def __init__(self, *, url: str, body: str, content_type: str, status: int = 200) -> None:
                self._url = url
                self._body = body.encode("utf-8")
                self.status = status
                self.headers = FakeHeaders({"Content-Type": content_type})

            def __enter__(self) -> "FakeResponse":
                return self

            def __exit__(self, *_args: object) -> None:
                return None

            def geturl(self) -> str:
                return self._url

            def read(self, _limit: int = -1) -> bytes:
                return self._body

        sitemap_xml = """
        <urlset>
          <url>
            <loc>https://example.org/grants/open-call/apply</loc>
            <title>Open Call Apply</title>
          </url>
        </urlset>
        """
        stdout = io.StringIO()

        def fake_urlopen(request: object, timeout: float = 0) -> FakeResponse:
            url = request.full_url  # type: ignore[attr-defined]
            if url.endswith("/sitemap.xml"):
                return FakeResponse(url="https://example.org/sitemap.xml", body=sitemap_xml, content_type="application/xml")
            raise AssertionError(f"Unexpected URL fetched: {url}")

        with (
            patch("sys.stdout", stdout),
            patch("runtime_intelligence.cli.urlopen", side_effect=fake_urlopen),
            patch(
                "runtime_intelligence.cli.ollama_json",
                side_effect=[{"ok": True}, {"urls": [], "reason": "None of the ranked URLs looked like a live funding page."}],
            ),
        ):
            exit_code = main(
                [
                    "sitemap",
                    "https://example.org/sitemap.xml",
                    "--homepage-url",
                    "https://example.org",
                    "--funder-name",
                    "Example Foundation",
                    "--review-limit",
                    "1",
                ]
            )

        payload = json.loads(stdout.getvalue())
        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["selection_method"], "gemma")
        self.assertEqual(payload["selected_urls"], [])
        self.assertEqual(payload["page_assessments"], [])

    def test_classify_command_accepts_plain_text_from_stdin(self) -> None:
        raw_response = {
            "is_funding_opportunity_page": True,
            "page_label": "opportunity_detail",
            "confidence": 0.91,
            "reason": "The piped content includes a deadline, funding amount, and application action.",
            "opportunities": [
                {
                    "title": "Open Science Catalyst Grant",
                    "url": "https://example.org/programs/open-science-catalyst-grant",
                    "status": "open",
                    "due_date": "2026-11-01",
                    "application_url": "https://example.org/programs/open-science-catalyst-grant/apply",
                }
            ],
        }
        stdin_text = (
            "Open Science Catalyst Grant. Applications close on 1 November 2026. "
            "Awards of up to USD 100,000 are available. Apply through the grants portal."
        )
        stdout = io.StringIO()

        with (
            patch("sys.stdin", io.StringIO(stdin_text)),
            patch("sys.stdout", stdout),
            patch("runtime_intelligence.intelligence.ollama_json", return_value=raw_response),
        ):
            exit_code = main(
                [
                    "classify",
                    "--stdin-format",
                    "text",
                    "--url",
                    "https://example.org/programs/open-science-catalyst-grant",
                    "--funder-name",
                    "Example Foundation",
                    "--homepage-url",
                    "https://example.org",
                ]
            )

        payload = json.loads(stdout.getvalue())
        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["page_label"], "opportunity_detail")
        self.assertEqual(payload["opportunities"][0]["title"], "Open Science Catalyst Grant")

    def test_extract_command_accepts_html_from_stdin(self) -> None:
        raw_response = {
            "opportunities": [
                {
                    "title": "Biomedical Seed Fund",
                    "type": "Grant",
                    "url": "https://example.org/programs/biomedical-seed-fund",
                    "status": "open",
                    "application_url": "/apply",
                }
            ]
        }
        stdin_html = """
        <html>
          <head>
            <title>Biomedical Seed Fund</title>
            <meta name="description" content="Up to USD 50,000 for translational pilots." />
          </head>
          <body>
            <h1>Biomedical Seed Fund</h1>
            <p>Applications close on 15 October 2026.</p>
            <p>Submit through the online portal.</p>
            <a href="/apply">Apply now</a>
          </body>
        </html>
        """
        stdout = io.StringIO()

        with (
            patch("sys.stdin", io.StringIO(stdin_html)),
            patch("sys.stdout", stdout),
            patch("runtime_intelligence.intelligence.ollama_json", return_value=raw_response),
        ):
            exit_code = main(
                [
                    "extract",
                    "--url",
                    "https://example.org/programs/biomedical-seed-fund",
                    "--funder-name",
                    "Example Foundation",
                    "--homepage-url",
                    "https://example.org",
                ]
            )

        payload = json.loads(stdout.getvalue())
        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["runtime_issues"], [])
        self.assertEqual(payload["opportunities"][0]["type"], "grant")
        self.assertEqual(payload["opportunities"][0]["application_url"], "https://example.org/apply")

    def test_module_entrypoint_exposes_subcommands(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        completed = subprocess.run(
            [sys.executable, "-m", "runtime_intelligence", "--help"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(completed.returncode, 0, msg=completed.stderr)
        self.assertIn("classify", completed.stdout)
        self.assertIn("extract", completed.stdout)
        self.assertIn("sitemap", completed.stdout)


if __name__ == "__main__":
    unittest.main()