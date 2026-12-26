"""Tests for AcoustiWell VTU BAI586 presentation generation."""
from __future__ import annotations

from pathlib import Path
import zipfile

from pptx import Presentation

from scripts.build_project_ppt import build_presentation


def test_build_presentation_preserves_17_slides_with_no_template_remnants(tmp_path: Path):
    out_path = tmp_path / "test_deck.pptx"
    built = build_presentation(output_path=out_path)
    assert built.exists()

    prs = Presentation(str(built))
    assert len(prs.slides) == 17

    title_text = "\n".join(sh.text_frame.text for sh in prs.slides[0].shapes if sh.has_text_frame)
    assert "AcoustiWell: Borewell Depth Estimation" in title_text
    assert "BAI586" in title_text

    banned = ("XYZ", "Spam", "Almeida", "Yusman", "Delany", "Kannada", "Team No : 1234", "SMS")
    with zipfile.ZipFile(built) as zf:
        for name in zf.namelist():
            if name.startswith("ppt/slides/") or name.startswith("ppt/notesSlides/"):
                if name.endswith(".xml"):
                    xml_txt = zf.read(name).decode("utf-8", errors="ignore")
                    for term in banned:
                        assert term not in xml_txt, f"Unexpected remnant {term!r} in {name}"
