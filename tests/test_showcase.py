"""Pages-only dependencies are deliberately absent from the NumPy core install."""

from importlib.util import find_spec
from pathlib import Path
import re
import tempfile
import unittest


HAS_SHOWCASE = all(find_spec(dep) for dep in ("markdown", "pymdownx", "matplotlib"))
if HAS_SHOWCASE:
    from docs.assets.generate_hero import read_version, render_tutorial, write_pages


@unittest.skipUnless(HAS_SHOWCASE, "Requires the Pages build dependencies")
class ShowcaseTests(unittest.TestCase):
    def test_release_uses_package_literal_without_import(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "exciview").mkdir()
            (root / "exciview/__init__.py").write_text(
                '__version__ = "1.2.3"\nraise AssertionError("do not import")\n'
            )
            self.assertEqual(read_version(root), "1.2.3")
            (root / "docs/tutorials").mkdir(parents=True)
            for name in ("dto", "average-density"):
                (root / f"docs/tutorials/{name}.md").write_text("# Title")
            write_pages(root, root)
            page = (root / "index.html").read_text(encoding="utf-8")
            self.assertEqual(page.count("v1.2.3"), 2)
            subpage = (root / "tutorials/dto.html").read_text(encoding="utf-8")
            self.assertIn('class="topbar-brand" href="../index.html"', subpage)
            self.assertIn('href="../index.html#flow"', subpage)
            self.assertIn('src="../assets/v2/exciview-emblem.svg"', subpage)
            self.assertNotIn('class="tutorial-toc"', subpage)

    def test_repository_pages(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            write_pages(repo, out)
            home = (out / "index.html").read_text(encoding="utf-8")
            self.assertNotIn("mathjax", home.lower())
            formulas = re.findall(r'<div class="module-eq">(.*?)</div>', home, re.S)
            self.assertEqual(len(formulas), 6)
            self.assertNotIn("$", "".join(formulas))
            self.assertIn('data-tab="avg"', home)
            for name, plot, diagram in (
                ("dto", "dto-benzene-benchmark", "dto-qbach-pipeline"),
                ("average-density", "avg-density-mgo", "avg-density-weights"),
            ):
                with self.subTest(tutorial=name):
                    page = (out / f"tutorials/{name}.html").read_text(encoding="utf-8")
                    before, article = page.split('<main class="tutorial-prose">')
                    self.assertIn('<aside class="tutorial-toc">', before)
                    self.assertIn('href="#prerequisites"', before)
                    self.assertIn('id="prerequisites"', article)
                    self.assertIn('class="tutorial-nav"', article)
                    self.assertNotIn("EXCIVIEW_FIGURE:", page)
                    figures = re.findall(r'<figure class="tutorial-figure">(.*?)</figure>', article, re.S)
                    self.assertEqual(len(figures), 2)
                    for figure, asset, ext in zip(figures, (plot, diagram), ("png", "svg")):
                        for theme in ("light", "dark"):
                            self.assertIn(
                                f'<img class="img-{theme}" src="../assets/v2/{asset}-{theme}.{ext}"',
                                figure,
                            )
                    self.assertIn('inlineMath: [["$", "$"]]', page)
                    self.assertIn('displayMath: [["$$", "$$"]]', page)
                    math = re.findall(r"([$]{1,2})(.+?)\1", article, re.S)
                    self.assertTrue(math)
                    for _, tex in math:
                        self.assertNotIn("<em>", tex)

    def test_diagram_attribute_order_and_alt_text(self):
        page = render_tutorial(
            '<p><img src="../assets/dto-qbach-pipeline-light.svg" title="Test" '
            'alt="A &amp; B"></p>'
        )
        self.assertEqual(page.count('alt="A &amp; B"'), 2)
        self.assertIn('../assets/v2/dto-qbach-pipeline-dark.svg', page)

    def test_math_survives_markdown_and_skips_code(self):
        tex = r"$w^{(h)}_{\mathbf{k}v} = \sum_c w_{\mathbf{k}vc}$"
        source = f"""| Weight |
| --- |
| {tex} |

$$
x_1 < y_2 & z_3 > 0
$$

`$inline_code$`

```sh
echo "$shell_var"
```
"""
        page = render_tutorial(source)
        self.assertIn(tex, page)
        self.assertIn("x_1 &lt; y_2 &amp; z_3 &gt; 0", page)
        self.assertNotIn("<em>", page)
        self.assertEqual(page.count('class="arithmatex"'), 2)
        self.assertIn("<code>$inline_code$</code>", page)
        self.assertIn("$shell_var", page)

    def test_local_and_manual_links_keep_fragments(self):
        page = render_tutorial(
            "[CLI](../cli-reference.md#8-exciview-dto) [DTO](dto.md#intro) "
            "[Average](average-density.md) [Here](#here) [Web](https://example.org/#there)"
        )
        for href in (
            "https://github.com/ruiyiQM/ExciView/blob/main/docs/cli-reference.md#8-exciview-dto",
            "dto.html#intro",
            "average-density.html",
            "#here",
            "https://example.org/#there",
        ):
            self.assertIn(f'href="{href}"', page)
