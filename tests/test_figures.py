

class TestJamaSupplementFiguresAreNamedByThePaper:
    """`eFigure 4` is how JAMA and NEJM label every figure in their online
    supplements, and the `e` is glued to the word rather than being a separate
    prefix token, so none of the `Supplementary|Supplemental|Extended Data`
    alternations reached it.

    MEASURED on the 909-paper Masliah sweep: main-document findings carried a
    figure label 97.4% of the time (747/767) against 79.4% in supplements
    (460/579), and 119 of the 139 unlabelled findings were supplementary.
    End to end on `10.1001--jamaneurol.2023.2560`: 0 of 31 evidence groups
    carried a label before, 31 of 31 after.
    """

    def _label(self, text: str):
        from metascience_observatory_image_analysis.extraction.figures import _CAPTION_RE
        m = _CAPTION_RE.match(text)
        if not m:
            return None
        kind = ("eFigure" if m.group("epref")
                else "Figure supplement" if m.group("sup") else "Figure")
        num = (m.group("num") or "").strip()
        return f"{kind} {num}".strip()

    def test_efigure_binds(self):
        assert self._label("eFigure 4. Kaplan-Meier curves") == "eFigure 4"
        assert self._label("eFig. 2 Something") == "eFigure 2"
        assert self._label("EFIGURE 7. X") == "eFigure 7"

    def test_the_e_is_KEPT_in_the_label(self):
        """Rendering `eFigure 4` as `Figure 4` points the reviewer at the main
        paper's Figure 4, which is a different image entirely -- the same
        collision the eLife `Figure supplement` case exists to prevent."""
        assert self._label("eFigure 4. X") != "Figure 4"

    def test_a_chapter_number_is_one_label(self):
        """A dissertation writes `Figure 2-7 Title`; the label is `Figure
        2-7`, not `Figure 2` with a body starting `7 Title`. MEASURED
        2026-09-14 on the Stiles (UCSD 2013) thesis, 28 figures in three
        chapters, every one previously filed under its chapter number."""
        from metascience_observatory_image_analysis.extraction.figures import _parse_caption_block
        assert _parse_caption_block("Figure 2-7 CCRII and CCRIV bind MAG.") == \
            ("Figure 2-7", "CCRII and CCRIV bind MAG")
        assert _parse_caption_block("Figure 3-10 Blah") == ("Figure 3-10", "Blah")
        assert _parse_caption_block("Figure 2\u20137 En dash") == ("Figure 2-7", "En dash")
        assert _parse_caption_block("Figure 1. mRNA levels") == ("Figure 1", "mRNA levels")
        assert _parse_caption_block("see Figure 1 for flow") is None

    def test_a_dotted_chapter_number_and_an_appendix_letter_are_one_label(self):
        """MEASURED 2026-09-14 on the Dickendesher (U Michigan 2013) thesis,
        314 pages, 58 figures: captions read `Figure 2.10:` and the appendix
        `Figure A1.1:`. The dotted form parsed but every key normaliser read
        `Figure 2`; the lettered form matched nothing, so the three appendix
        figures were not figures at all. The label is the canonical spelling
        (`figure_context.figure_key`), or the caption never joins its panels."""
        from metascience_observatory_image_analysis.extraction.figures import (
            _parse_caption_block, canonical_figure_number)
        assert _parse_caption_block("Figure 2.10: NgR1 and NgR3 show similar preferences.") == \
            ("Figure 2-10", "NgR1 and NgR3 show similar preferences")
        assert _parse_caption_block("Figure A1.1: Generation of Tmem125-/- mice.") == \
            ("Figure A1-1", "Generation of Tmem125-/- mice")
        assert _parse_caption_block("Figure A1. Targeting strategy.") == ("Figure A1", "Targeting strategy")
        assert _parse_caption_block("Figure S2-3 Supplement of a thesis.") == ("Figure S2-3", "Supplement of a thesis")
        # The letter must be glued to a digit: these carry no number.
        assert _parse_caption_block("Figure legends are below.") is None
        assert _parse_caption_block("Figure shows the result.") is None
        assert canonical_figure_number("2\u201307") == "2-7"
        assert canonical_figure_number("S 03") == "S3"
        assert canonical_figure_number("A. 1") == "A1"
        import pytest
        with pytest.raises(ValueError):
            canonical_figure_number("legends")

    def test_a_list_of_figures_page_yields_no_captions(self):
        """A dissertation's List of Figures prints every caption opener with dot
        leaders and a page number. MEASURED 2026-09-14 on the Stiles (UCSD 2013)
        thesis: two such pages yielded 27 caption-shaped entries and the caption
        resolver served the contents line instead of the caption under the
        figure. Two signals, both required: two caption openers AND two dot-
        leader lines. A figure page with two captions has no leaders; a List of
        Tables has leaders and no figure openers."""
        import pytest
        fitz = pytest.importorskip("fitz")
        from metascience_observatory_image_analysis.extraction.figures import (
            find_captions_in_blocks, is_contents_page)

        def page_of(lines):
            doc = fitz.open()
            pg = doc.new_page(width=612, height=792)
            y = 80.0
            for text in lines:
                pg.insert_textbox(fitz.Rect(60, y, 552, y + 40), text, fontsize=9)
                y += 60
            return doc, pg

        doc, contents = page_of([
            "LIST OF FIGURES",
            "Figure 1-1. Illustration of the environmental components of the CNS. ........ 4",
            "Figure 1-2. Structures of the 3 isoforms of Nogo (A, B, and C). ................ 7",
            "Figure 2-7. CCRII and CCRIV bind MAG with high affinity. . . . . . . . . . . 51",
        ])
        assert is_contents_page(contents) is True
        assert find_captions_in_blocks(contents) == []
        doc.close()

        doc, figure_page = page_of([
            "Figure 2-7 CCRII and CCRIV bind MAG with high affinity in RAP-reversible manner.",
            "Figure 2-8 A second figure on the same page, and no leaders anywhere.",
        ])
        assert is_contents_page(figure_page) is False
        assert [row[0] for row in find_captions_in_blocks(figure_page)] == \
            ["Figure 2-7", "Figure 2-8"]
        doc.close()

        doc, tables = page_of([
            "LIST OF TABLES",
            "Table 1-1. Clinical trials to date. ........................................ 19",
            "Table 2-1. Antibodies used. ................................................ 40",
        ])
        assert is_contents_page(tables) is False
        assert find_captions_in_blocks(tables) == []
        doc.close()

    def test_plain_figures_are_unaffected(self):
        assert self._label("Figure 3. X") == "Figure 3"
        assert self._label("Fig. 2 Something") == "Figure 2"
        assert self._label("Figure supplement 3. Y") == "Figure supplement 3"

    def test_ordinary_e_words_do_not_become_figures(self):
        """`e` in front of `Fig` is the whole rule, so the risk is a sentence
        opening with a word that starts `eFig`-ish. These must stay prose."""
        for text in ("effigy of a saint stood there",
                     "Effect of treatment on X",
                     "Efficiency was measured at 20%",
                     "The neurons were counted"):
            assert self._label(text) in (None, "Figure", "eFigure"), text
            lab = self._label(text)
            assert lab is None or not any(c.isdigit() for c in lab), text


class TestSupplementaryFiguresGetTheirOwnLabel:
    """MEASURED 2026-09-14 on `10.1016--j.jalz.2018.02.017`: the caption
    parser, `figure_key` and `pmc_figures.normalise_label` each consumed the
    `Supplementary` prefix and emitted `Figure N`, while the publisher
    manifest said `Figure SN` for the same picture -- six figures filed under
    three labels, a manufactured cross-figure match waiting to happen. One
    canonical form now: the supplementary family is `Figure S<n>`.
    """

    def _p(self, text):
        from metascience_observatory_image_analysis.extraction.figures import _parse_caption_block
        return _parse_caption_block(text)

    def test_the_supplementary_family_emits_figure_s(self):
        assert self._p("Supplementary Figure 3. Blah") == ("Figure S3", "Blah")
        assert self._p("Supplemental Fig. 2 Something") == ("Figure S2", "Something")
        assert self._p("Supp. Fig. 4. X") == ("Figure S4", "X")
        assert self._p("Supporting Figure 1. Y") == ("Figure S1", "Y")

    def test_a_letter_the_authors_wrote_is_kept(self):
        """`Fig. S1` and `Figure S2-3` are already in the canonical form;
        the S is never doubled, and S is not a chapter letter."""
        assert self._p("Supplementary Figure S3. Z") == ("Figure S3", "Z")
        assert self._p("Figure S2-3 Supplement of a thesis.") == \
            ("Figure S2-3", "Supplement of a thesis")
        assert self._p("Supplementary Figure 2-3 chapter") == ("Figure S2-3", "chapter")

    def test_extended_data_online_and_appendix_keep_todays_form(self):
        """Only the supplementary family takes the S; the other prefixes
        keep today's behaviour until a corpus case says otherwise."""
        assert self._p("Extended Data Fig. 2. Q") == ("Figure 2", "Q")
        assert self._p("Appendix Figure A1. T") == ("Figure A1", "T")
        assert self._p("Online Figure 5. U") == ("Figure 5", "U")

    def test_elife_figure_supplement_is_a_different_thing(self):
        assert self._p("Figure supplement 3. X") == ("Figure supplement 3", "X")
        assert self._p("Figure 3. mRNA") == ("Figure 3", "mRNA")

    def test_the_helper_decides_only_whether_the_s_belongs(self):
        from metascience_observatory_image_analysis.extraction.figures import supplementary_figure_number as s
        assert s("3", "Supplementary ") == "S3"
        assert s("3", "Supporting ") == "S3"
        assert s("S3", "Supplementary ") == "S3"
        assert s("A1", "Supplementary ") == "A1"
        assert s("3", "") == "3"
        assert s("3", "Extended Data ") == "3"


class TestCaptionLayoutsAndPanelReferences:
    """2026-10-01. Two shapes the anchored caption opener got wrong."""

    @staticmethod
    def _parse(text):
        from metascience_observatory_image_analysis.extraction.figures import _parse_caption_block
        return _parse_caption_block(text)

    def test_bmc_title_first_caption_is_a_caption(self):
        """10.1186/1471-2202-9-109 (BMC Neurosci 2008) prints `Title\\nFigure
        N\\nTitle. Body` in one block: 57 eligible panels, no figure label.
        The title wraps differently in its repeat and breaks at a hyphen."""
        block = ("Neuropathological analysis of intracellular Aβ immunoreactivity "
                 "in the brains of APP tg mice treated with LV-NEP\nFigure 3\n"
                 "Neuropathological analysis of intracellular Aβ immunoreactivity "
                 "in the brains of APP tg mice treated with LV-\nNEP. (A-C) Images of "
                 "intracellular Aβ immunoreactivity.")
        label, body = self._parse(block)
        assert label == "Figure 3"
        assert body.startswith("Neuropathological analysis")
        two_line_title = ("Behavioral performance in the water maze of APP tg mice "
                          "that received bilateral injections of LV-NEP into the "
                          "neocortex and \nhippocampus\nFigure 5\nBehavioral performance "
                          "in the water maze of APP tg mice that received bilateral "
                          "injections of LV-NEP into the neocortex and hippocampus. (A)")
        assert self._parse(two_line_title)[0] == "Figure 5"

    def test_prose_above_a_label_line_is_not_a_title(self):
        """The text above the label must be repeated below it."""
        assert self._parse("Results are shown below.\nFigure 2\nA different "
                           "caption entirely.") is None
        assert self._parse("IP: beclin1\nFig. S2a\n") is None
        assert self._parse("Short\nFigure 2\nShort") is None   # too short to be a title

    def test_panel_references_printed_in_artwork_are_not_captions(self):
        """10.1038/ncb2090 pp. 24-25: raw blot scans tagged `Fig.3f`,
        `Fig.7i\\nFig.7d\\nFig.7f`, `Fig. 2d` -- 24 blocks parsed as captions
        `Figure 1`-`Figure 8`, labelling the scan pages as the main figures."""
        for block in ["Fig.3f\n", "Fig.3f\nFig.3f\n", "Fig.7i\nFig.7d\nFig.7f\n",
                      "Fig. 2d\n", "Fig.8h\nFig.8h\n"]:
            assert self._parse(block) is None, block
        # Unaffected: a bare label (Research Square figure pages), a caption
        # whose label carries panels, and a supplementary caption.
        assert self._parse("Figure 1") == ("Figure 1", "")
        assert self._parse("Fig. 4a,b Laser scanning confocal studies")[0] == "Figure 4"
        assert self._parse("Figure S10 Full scan of key blot experiments\n")[0] == "Figure S10"
