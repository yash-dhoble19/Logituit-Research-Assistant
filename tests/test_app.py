"""Integration checks for retrieval, crawl parsing, and the Groq request contract."""
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi import HTTPException
from pydantic import ValidationError

from app import Ask, app, ask, evaluation, home, info
from crawl import Crawler, extract_html, site_url
from rag import GROQ_URL, MODEL, get_index


class ApplicationTests(TestCase):
    @classmethod
    def setUpClass(cls):
        app.state.index = get_index()

    def test_local_demo_shows_citations(self):
        self.assertIn("Explore Logituit", home().path.read_text(encoding="utf-8"))
        self.assertGreater(info()["pages"], 30)
        self.assertTrue(evaluation().path.is_file())
        result = ask(Ask(
            question="Which Singapore broadcaster adopted LogixPlayer for FIFA 2026?",
            mode="offline",
        ))
        self.assertTrue(result["answered"])
        self.assertIn("Mediacorp", result["answer"])
        self.assertTrue(any(source["cited"] and "logituit.com" in source["url"]
                            for source in result["sources"]))
        with self.assertRaises(ValidationError):
            Ask(question="  ")

    @patch.dict("os.environ", {"GROQ_API_KEY": "local-test-token"})
    @patch("rag.requests.post")
    def test_live_mode_uses_requested_model_with_server_side_key(self, post):
        post.return_value = self.groq_response(1)
        result = ask(Ask(
            question="Which Singapore broadcaster adopted LogixPlayer for FIFA 2026?",
            mode="groq",
        ))
        self.assertIn("Mediacorp. [1]", result["answer"])
        self.assertEqual(result["usage"]["total_tokens"], 100)
        self.assertEqual(post.call_args.args[0], GROQ_URL)
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer local-test-token")
        self.assertEqual(post.call_args.kwargs["json"]["model"], MODEL)
        self.assertIn('"sources"', post.call_args.kwargs["json"]["messages"][1]["content"])
        self.assertNotIn("local-test-token", str(result))

    @patch.dict("os.environ", {"GROQ_API_KEY": "local-test-token"})
    @patch("rag.requests.post")
    def test_live_mode_rejects_source_outside_retrieved_context(self, post):
        post.return_value = self.groq_response(999)
        with self.assertRaises(HTTPException) as context:
            ask(Ask(
                question="Which Singapore broadcaster adopted LogixPlayer for FIFA 2026?",
                mode="groq",
            ))
        self.assertEqual(context.exception.status_code, 502)
        self.assertIn("unavailable source", context.exception.detail)

    @staticmethod
    def groq_response(source_id):
        response = Mock(ok=True, status_code=200)
        response.json.return_value = {
            "choices": [{"finish_reason": "stop", "message": {
                "content": ('{"answered":true,"claims":[{"text":"Mediacorp.","source_ids":['
                            + str(source_id) + ']}]}')
            }}],
            "usage": {"total_tokens": 100},
        }
        return response


class CrawlTests(TestCase):
    def test_url_filter_and_main_extraction(self):
        self.assertIsNone(site_url("https://logituit.com.example.com/about/"))
        self.assertIsNone(site_url("https://logituit.com@other.example/about/"))
        self.assertIsNone(site_url("/wp-admin/"))
        self.assertIsNone(site_url("/assets/document.pdf"))
        self.assertEqual(site_url("/about?tracking=example#skip"), "https://logituit.com/about/")
        self.assertEqual(site_url("/?paged=2&tracking=example"), "https://logituit.com/?paged=2")
        page, links = extract_html("""
            <html><head><title>About</title><link rel="canonical" href="/about/"></head><body>
            <nav><a href="/careers/">Careers</a><a href="https://external.example/">External</a></nav>
            <main><h2>Company</h2><p>This company builds streaming applications.</p>
                  <div class="elementor-popup-modal"><form><p>Hidden form boilerplate.</p></form></div></main>
            <footer><p>Sitewide footer text belongs outside the index.</p></footer>
            </body></html>""", "https://logituit.com/company/")
        self.assertEqual(page["url"], "https://logituit.com/about/")
        self.assertEqual(page["sections"], [{
            "heading": "Company", "text": "This company builds streaming applications."
        }])
        self.assertEqual(links, ["https://logituit.com/careers/"])

    def test_sitemap_discovery_rate_and_robots(self):
        crawler = Crawler(0.5)
        def fixture(url, kind):
            if kind == "robots":
                return url, b"User-agent: *\nDisallow: /private/\nCrawl-delay: 2\n", "text/plain", 200
            if url.endswith("wp-sitemap.xml"):
                xml = b'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><url><loc>https://logituit.com/about/</loc></url></urlset>'
                return url, xml, "text/xml", 200
            raise ValueError("http_404")

        with patch.object(crawler, "fetch", side_effect=fixture):
            urls = crawler.discover(["https://logituit.com/"], True)
        self.assertIn("https://logituit.com/about/", urls)
        self.assertEqual(crawler.delay, 2)
        self.assertFalse(crawler.robots.can_fetch("LogituitInterviewResearchBot", "https://logituit.com/private/page/"))

