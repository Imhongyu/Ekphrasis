from __future__ import annotations

import ast
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ReleaseIntegrityTests(unittest.TestCase):
    def test_release_validator_accepts_public_package(self) -> None:
        completed = subprocess.run(
            [sys.executable, "scripts/validate_final_release.py"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )

        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertNotIn("anonymous", completed.stdout.lower())

    def test_paper_source_is_deanonymized(self) -> None:
        source = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")

        self.assertIn("Hongyu Luo", source)
        self.assertIn("Yangqiu Song", source)
        self.assertIn(r"\usepackage[preprint]{acl}", source)
        self.assertNotIn("First Author", source)

    def test_every_author_name_row_is_explicitly_bold(self) -> None:
        source = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")

        first_row = (
            r"\textbf{Hongyu Luo, He Wang, Huihao Jing, Hong Ting Tsang, "
            r"Yuxuan Liu,} \\"
        )
        second_row = (
            r"\textbf{Wuganjing Song, Yauwai Yim, Chunyang Li, Yangqiu Song} \\"
        )
        self.assertIn(first_row, source)
        self.assertIn(second_row, source)

    def test_author_block_uses_compact_single_affiliation_layout(self) -> None:
        source = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
        author_block = source.split(r"\author{", 1)[1].split(
            "\n}\n\n\\begin{document}", 1
        )[0]

        self.assertEqual(author_block.count(r"\\"), 3)
        self.assertEqual(author_block.count("connect.ust.hk"), 1)
        self.assertNotIn("Department of Computer Science and Engineering", author_block)
        self.assertNotIn(r"\setlength\titlebox", source)
        self.assertIn(
            "The Hong Kong University of Science and Technology, Hong Kong SAR, China",
            author_block,
        )

    def test_paper_title_links_public_repository(self) -> None:
        source = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
        repository_url = "https://github.com/Imhongyu/Ekphrasis"
        title_block = source.split(r"\title{", 1)[1].split("\n\n\\author{", 1)[0]

        self.assertEqual(source.count(repository_url), 1)
        self.assertIn(
            rf"\thanks{{\href{{{repository_url}}}{{github.com/Imhongyu/Ekphrasis}}}}",
            title_block,
        )
        self.assertIn(
            r"\PassOptionsToPackage{hyperfootnotes=false}{hyperref}", source
        )

    def test_plot_outputs_stay_inside_public_repository(self) -> None:
        source = (
            ROOT / "scripts" / "plot_data_driven_figures_and_tables.py"
        ).read_text(encoding="utf-8")
        tree = ast.parse(source)
        assignment = next(
            node
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "TEX_FIG_DIR" for target in node.targets)
        )

        self.assertEqual(ast.unparse(assignment.value), "ROOT / 'paper' / 'figures'")

    def test_figure_target_uses_writable_font_caches(self) -> None:
        makefile = (ROOT / "Makefile").read_text(encoding="utf-8")

        self.assertIn("CACHE_DIR ?= /tmp/ekphrasis-cache", makefile)
        self.assertIn('XDG_CACHE_HOME="$(CACHE_DIR)"', makefile)
        self.assertIn('MPLCONFIGDIR="$(CACHE_DIR)/matplotlib"', makefile)

    def test_plot_script_uses_headless_backend(self) -> None:
        source = (
            ROOT / "scripts" / "plot_data_driven_figures_and_tables.py"
        ).read_text(encoding="utf-8")

        backend_line = 'os.environ.setdefault("MPLBACKEND", "Agg")'
        self.assertIn(backend_line, source)
        self.assertLess(source.index(backend_line), source.index("import matplotlib as mpl"))

    def test_preview_plot_reads_paper_sources_inside_repository(self) -> None:
        source = (ROOT / "scripts" / "plot_nature_preview.py").read_text(
            encoding="utf-8"
        )

        self.assertIn("TEX_FIG_DIR = ROOT / \"paper\" / \"figures\"", source)
        self.assertNotIn("ROOT.parent", source)


if __name__ == "__main__":
    unittest.main()
