"""Make one synthetic article with a known match in its supplementary PDF."""

from io import BytesIO
from pathlib import Path
import argparse

import fitz
from PIL import Image, ImageDraw
import random


def make_demo(root: Path):
    folder = root / "sample-paper"
    folder.mkdir(parents=True, exist_ok=False)
    rng = random.Random(2026)
    image = Image.new("RGB", (480, 320), "#12293e")
    draw = ImageDraw.Draw(image)
    for _ in range(450):
        x, y = rng.randrange(480), rng.randrange(320)
        r = rng.randrange(2, 12)
        draw.ellipse(
            (x - r, y - r, x + r, y + r), fill=rng.choice(["#218c89", "#8bd8bd", "#33506c"])
        )
    buf = BytesIO()
    image.save(buf, "PNG")
    for stem, label in (("sample-paper", "Figure 1"), ("supplement", "Figure S1")):
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_text((55, 90), "Image audit demonstration", fontsize=19)
            page.insert_image(fitz.Rect(55, 130, 535, 450), stream=buf.getvalue())
            page.insert_text(
                (55, 485), f"{label}. Synthetic example. The same image appears in both PDFs."
            )
            doc.save(folder / f"{stem}.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    make_demo(parser.parse_args().directory)
