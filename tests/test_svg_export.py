"""Tests for SVG export and for reading SVG blocks the same way everywhere."""

import base64
import gzip
import io
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
import resvg_py
from PIL import Image

from image_regeneration.__main__ import main
from image_regeneration.config import InputError, Settings
from image_regeneration.export import save_png, save_svg
from image_regeneration.genes import random_individual
from image_regeneration.images import load_blocks, load_svg_blocks, load_target
from image_regeneration.renderers import CpuRenderer

SAMPLES = Path(__file__).parent.parent / "samples"
LANDSCAPE = SAMPLES / "landscape.svg"
SQUARE = SAMPLES / "blocks" / "square.svg"
SVG = "{http://www.w3.org/2000/svg}"


def save_block(path: Path, content: str, attributes: str = 'viewBox="0 0 60 40"') -> Path:
    """Save an SVG with the given root attributes."""
    path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f"{attributes}>{content}</svg>"
    )
    return path


def shaded(first: str, second: str) -> str:
    """Return a drawing whose ids and classes are the same for every color."""
    return (
        f'<defs><linearGradient id="a"><stop stop-color="{first}"/>'
        f'<stop offset="1" stop-color="{second}"/></linearGradient>'
        '<clipPath id="c"><path d="M0 0H60L40 40H0Z"/></clipPath></defs>'
        "<style>.x{fill:url(#a)}</style>"
        '<rect class="x" width="60" height="40" clip-path="url(#c)"/>'
        '<rect x="9" y="9" width="2" height="2" fill="#fff"/>'
    )


@pytest.mark.parametrize("size", [640, 1500])
@pytest.mark.parametrize("keep", ["none", "some", "all"])
def test_svg_matches_png(tmp_path: Path, size: int, keep: str) -> None:
    paths = [
        *sorted((SAMPLES / "blocks").glob("*.svg")),
        save_block(tmp_path / "a.svg", shaded("#a40", "#024")),
        save_block(tmp_path / "b.svg", shaded("#111", "#777"), 'width="60" height="40"'),
        save_block(tmp_path / "c.svg", shaded("#0a0", "#408"), 'width="15mm" height="30pt"'),
        save_block(tmp_path / "d.svg", shaded("#fff", "#000"), ""),
        save_block(tmp_path / "black.svg", '<circle cx="9" cy="9" r="9" fill-opacity=".5"/>', ""),
    ]
    target = load_target(LANDSCAPE, 320)
    keeping = {"none": [], "some": paths[::2], "all": paths}[keep]
    renderer = CpuRenderer(target, load_blocks(paths, keep_colors=keeping))
    genes = random_individual(
        Settings(block_count=300, min_block_px=10), len(paths), target, np.random.default_rng(1)
    )
    save_png(renderer, genes, size, tmp_path / "out.png")
    save_svg(renderer, load_svg_blocks(paths), genes, size, tmp_path / "out.svg")
    drawn = io.BytesIO(resvg_py.svg_to_bytes(svg_path=str(tmp_path / "out.svg")))
    with Image.open(tmp_path / "out.png") as png, Image.open(drawn) as svg:
        assert svg.size == png.size
        difference = np.abs(np.asarray(svg.convert("RGB"), float) - np.asarray(png, float))
    # Only edges differ, a little more where a block's own colors contrast more.
    assert np.percentile(difference, 90) <= 1
    assert difference.mean() < 1
    assert np.percentile(difference, 99) < (12 if keep == "none" else 20)
    # Kept colors go through no filter at all.
    filters = (tmp_path / "out.svg").read_text().count("<filter")
    assert filters == sum(paths[int(kind)] not in keeping for kind in genes[:, 0])


@pytest.mark.parametrize(
    "attributes",
    [
        'viewBox="0 0 60 40"',
        'viewBox="0,0 60,40" width="30"',
        'viewBox="0 0 60 40" width="100%" height="100%"',
        'viewBox="0 0 60 40" width="1.5mm" height="1mm" x="9" y="9"',
        'width="60" height="40px"',
        'width="100%"',
        'viewBox="0 0 -60 -40"',
        "",
    ],
)
def test_block_shape_does_not_depend_on_how_its_size_is_written(
    tmp_path: Path, attributes: str
) -> None:
    path = save_block(tmp_path / "b.svg", '<rect width="60" height="40"/>', attributes)
    alpha = load_blocks([path]).textures[0][0, 1:-1, 1:-1, 1]
    # 60 x 40 fills the width and 341 of the 512 rows.
    assert (alpha[85:426] == 1).all()
    assert (alpha[:85] == 0).all() and (alpha[426:] == 0).all()


@pytest.mark.parametrize("unit", [0.01, 1, 500])
def test_drawing_without_a_size_is_measured(tmp_path: Path, unit: float) -> None:
    # Drawn at full size, the largest is 30000 x 20000 px and is refused.
    content = f'<rect width="{60 * unit}" height="{40 * unit}"/>'
    alpha = load_blocks([save_block(tmp_path / "b.svg", content, "")]).textures[0][0, 1:-1, 1:-1, 1]
    assert (alpha[86:425] == 1).all()
    assert (alpha[:84] == 0).all() and (alpha[427:] == 0).all()


@pytest.mark.parametrize(
    "start",
    [
        '<?xml version="1.0" encoding="utf8"?>',
        '<?xml version="1.0" encoding="gb2312"?>',
        '<?xml version="1.0" encoding="foo"?>',
        '\n<?xml version="1.0"?>',
        "\ufeff",
    ],
)
def test_utf_8_is_read_whatever_the_file_declares(tmp_path: Path, start: str) -> None:
    path = save_block(tmp_path / "b.svg", '<title>\u00e9</title><rect width="60" height="40"/>')
    path.write_text(start + path.read_text("utf-8"), "utf-8")
    assert load_blocks([path]).textures[0].any()


def test_only_the_missing_side_is_measured(tmp_path: Path) -> None:
    path = tmp_path / "tall.svg"
    path.write_text('<svg width="100%" height="400"><rect width="600" height="300"/></svg>')
    assert load_target(path, 600).shape == (400, 600, 3)


def test_impossible_size_is_refused(tmp_path: Path) -> None:
    path = save_block(tmp_path / "b.svg", "<rect/>", 'width="1e-310" height="1e-310"')
    with pytest.raises(InputError, match="Cannot read"):
        load_blocks([path])


def test_root_style_and_transform_apply_once(tmp_path: Path) -> None:
    # Turned half a circle around its center, the left half ends up on the right.
    path = save_block(
        tmp_path / "b.svg",
        '<style>svg{opacity:.5}</style><rect width="30" height="60"/>',
        'width="600" height="600" viewBox="0 0 60 60" transform="rotate(180)"',
    )
    alpha = load_blocks([path]).textures[0][0, 1:-1, 1:-1, 1]
    assert alpha[:, :255] == pytest.approx(0, abs=0.01)
    assert alpha[:, 257:] == pytest.approx(0.5, abs=0.01)


def test_compressed_svg_is_read(tmp_path: Path) -> None:
    (tmp_path / "b.svg").write_bytes(gzip.compress(SQUARE.read_bytes()))
    compressed, plain = load_blocks([tmp_path / "b.svg"]), load_blocks([SQUARE])
    assert np.array_equal(compressed.textures[0], plain.textures[0])


def test_nothing_in_a_block_can_run_or_load(tmp_path: Path) -> None:
    hostile = save_block(
        tmp_path / "b.svg",
        '<script>fetch("http://example.com")</script><g onclick="alert(1)">'
        '<text>A<animate attributeName="x" to="9"/>B</text></g>'
        '<foreignObject><p xmlns="http://www.w3.org/1999/xhtml">C</p></foreignObject>'
        "<style>@-webkit-keyframes f{to{opacity:0}} @keyframes f{to{opacity:0}}</style>"
        '<use xlink:href="http://example.com/d.svg#e"/><rect width="60" height="40"/>',
        'viewBox="0 0 60 40" onload="alert(2)" style="background:red"',
    )
    paths = [hostile, SQUARE]
    renderer = CpuRenderer(np.zeros((40, 60, 3), np.float32), load_blocks(paths))
    genes = np.array([[kind % 2, 0.5, 0.5, 0.5, 0, 1, 1, 1, 1] for kind in range(6)], np.float32)
    save_svg(renderer, load_svg_blocks(paths), genes, 60, tmp_path / "out.svg")

    root = ElementTree.parse(tmp_path / "out.svg").getroot()
    # Blocks may only appear as images, where browsers never run scripts or load other files.
    assert {element.tag.removeprefix(SVG) for element in root.iter()} == {
        *("svg", "defs", "image", "rect", "filter", "feColorMatrix", "g", "use")
    }
    images = [image.get("href", "") for image in root.iter(f"{SVG}image")]
    assert len(images) == len(paths)
    assert [use.get("href") for use in root.iter(f"{SVG}use")] == ["#block0", "#block1"] * 3
    prefix = "data:image/svg+xml;base64,"
    assert all(image.startswith(prefix) for image in images)
    stored = base64.b64decode(images[0].removeprefix(prefix)).decode()
    for word in ("script", "foreignObject", "animate ", "keyframes", "onload", "onclick"):
        assert word not in stored
    assert "background:none!important" in ElementTree.fromstring(stored).get("style", "")
    assert "".join(ElementTree.fromstring(stored).itertext()).startswith("AB")


def test_blocks_that_cannot_be_exported_are_refused(tmp_path: Path) -> None:
    Image.new("RGB", (8, 8)).save(tmp_path / "b.png")
    linked = save_block(tmp_path / "linked.svg", '<image xlink:href="b.png"/>')
    for path, reason in ((tmp_path / "b.png", "is not an SVG"), (linked, "links to another file")):
        with pytest.raises(InputError, match=reason):
            load_svg_blocks([SQUARE, path])


def test_command_exports_svg(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    output = tmp_path / "out.svg"
    options = f"-o {output} --generations 50 --resolution 96 --block-count 50 --output-size 500"
    assert main([str(LANDSCAPE), str(SQUARE), *options.split()]) == 0
    assert ElementTree.parse(output).getroot().get("width") == "500"

    output.unlink()
    Image.new("RGB", (8, 8), "white").save(tmp_path / "b.png")
    assert main([str(LANDSCAPE), str(SQUARE), str(tmp_path / "b.png"), *options.split()]) == 1
    assert "b.png is not an SVG" in caplog.text
    assert not output.exists()
