"""Pages-only dependencies are deliberately absent from the NumPy core install."""

from importlib.util import find_spec
from pathlib import Path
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
