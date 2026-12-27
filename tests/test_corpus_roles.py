"""Image roles from JATS: figures against tables, equations and scanned pages."""
from metascience_observatory_image_analysis.image_forensics import corpus_roles as cr

XML = b"""<?xml version="1.0"?>
<!DOCTYPE article PUBLIC "-//NLM//DTD JATS (Z39.96) Journal Archiving and Interchange DTD v1.4//EN" "x.dtd">
<article xmlns:xlink="http://www.w3.org/1999/xlink"><body>
 <fig id="f1"><caption><p>A blot.</p></caption><graphic xlink:href="pone.0047199.g001"/></fig>
 <fig-group><fig><alternatives><graphic xlink:href="dir/Fig2A.TIF"/></alternatives></fig></fig-group>
 <table-wrap id="t1"><graphic xlink:href="pone.0047199.t001.jpg"/></table-wrap>
 <p>where <inline-formula><inline-graphic xlink:href="pone.0047199.e005.jpg"/></inline-formula> holds</p>
 <graphic xlink:title="scanned-page" xlink:href="envhper00409-0045.png"/>
 <supplementary-material><media xlink:href="movie1.mp4"/></supplementary-material>
 <p><graphic xlink:href="loose.jpg"/></p>
 <table-wrap><graphic xlink:href="pone.0047199.g001"/></table-wrap>
</body></article>"""


def test_each_container_gives_its_role_and_a_figure_is_never_called_a_table():
    roles = cr.graphic_roles(XML)
    assert cr.role_of(roles, "PMC1.1/pone.0047199.g001.jpg") == "figure"     # first mention wins
    assert cr.role_of(roles, "PMC1.1/fig2a.jpg") == "figure"                 # case and extension differ
    assert cr.role_of(roles, "PMC1.1/pone.0047199.t001.jpg") == "table"
    assert cr.role_of(roles, "PMC1.1/pone.0047199.e005.jpg") == "formula"
    assert cr.role_of(roles, "PMC1.1/envhper00409-0045.png") == "scanned_page"
    assert cr.role_of(roles, "PMC1.1/loose.jpg") == "other"
    assert cr.role_of(roles, "PMC1.1/movie1.mp4") == "supplementary"
    assert {"table", "formula", "scanned_page"} == set(cr.NOT_SEARCHED)


def test_a_missing_or_unlisted_file_is_named_not_filtered(tmp_path):
    roles = cr.graphic_roles(XML)
    assert cr.role_of(roles, "PMC1.1/never-mentioned.jpg") == cr.UNLISTED
    assert cr.role_of(None, "PMC1.1/anything.jpg") == cr.NO_XML
    assert cr.UNLISTED not in cr.NOT_SEARCHED and cr.NO_XML not in cr.NOT_SEARCHED
    assert cr.article_roles(tmp_path, "PMC1.1") is None                      # no XML on disk
    (tmp_path / "PMC1.1.xml").write_bytes(XML)
    assert cr.article_roles(tmp_path, "PMC1.1")["loose"] == "other"
    (tmp_path / "PMC2.1.xml").write_bytes(b"")
    assert cr.article_roles(tmp_path, "PMC2.1") is None                      # unreadable
