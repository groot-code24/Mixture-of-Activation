import numpy as np

from moa_causal.data.wikitext import split_articles


def test_split_articles_ignores_inline_equation_lines():
    lines = ["", " = Constant k filter = \n", "", " text before\n",
             " = 1 rad / s and a nominal impedance k = \n", " 1 ohm .\n", "",
             " = = Section = = \n", "", " more\n", "", " = Next Article = \n", "", " body\n"]
    arts = split_articles(lines)
    assert [t for t, _ in arts] == ["Constant k filter", "Next Article"]
    assert "1 rad / s" in arts[0][1] and "= = Section = =" in arts[0][1]
