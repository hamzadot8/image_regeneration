"""Tests for block preparation, color modes, rendering, scoring and the command line."""

import logging
import struct
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from image_regeneration import checkpoint, images
from image_regeneration.__main__ import main
from image_regeneration.config import InputError, Settings
from image_regeneration.genes import BLUE, RED, SCALE, random_individual
from image_regeneration.images import TEXTURE_SIZE, load_blocks, load_target
from image_regeneration.renderers import CpuRenderer, similarity

SAMPLES = Path(__file__).parent.parent / "samples"
LANDSCAPE = SAMPLES / "landscape.svg"
TRIANGLES = sorted((SAMPLES / "blocks").glob("triangle-*.svg"))


def save_png(path: Path, color: tuple[int, ...], size: tuple[int, int] = (64, 64)) -> Path:
    """Save a one-color RGBA picture."""
    Image.new("RGBA", size, color).save(path)
    return path


def texture(path: Path) -> np.ndarray:
    """Return a block's largest texture without its transparent border."""
    return load_blocks([path]).textures[0][0, 1:-1, 1:-1]


def gene(x: float, y: float, scale: float, rotation: float = 0, opacity: float = 1) -> np.ndarray:
    """Return a population holding one red block."""
    return np.array([[[0, x, y, scale, rotation, 1, 0, 0, opacity]]], np.float32)


def test_target_formats_agree(tmp_path: Path) -> None:
    target = load_target(LANDSCAPE, 640)
    assert target.shape == (427, 640, 3)
    picture = Image.fromarray((target * 255).round().astype(np.uint8))
    for name, tolerance in (("t.png", 1e-6), ("t.jpg", 0.02)):
        picture.save(tmp_path / name)
        assert np.abs(load_target(tmp_path / name, 640) - target).mean() < tolerance


def test_target_flattens_onto_white_and_only_shrinks(tmp_path: Path) -> None:
    path = save_png(tmp_path / "t.png", (255, 0, 0, 0), (100, 50))
    assert load_target(path, 640).shape == (50, 100, 3)
    assert load_target(path, 40).shape == (20, 40, 3)
    assert (load_target(path, 640) == 1).all()


def test_16_bit_grey_keeps_its_shades(tmp_path: Path) -> None:
    Image.fromarray(np.full((8, 8), 32768, np.uint16)).save(tmp_path / "t.png")
    assert load_target(tmp_path / "t.png", 640) == pytest.approx(0.5, abs=0.01)


def test_block_lightest_area_becomes_white(tmp_path: Path) -> None:
    pixels = np.zeros((64, 64, 4), np.uint8)
    pixels[:, :32] = (120, 60, 0, 255)
    pixels[:, 32:] = (60, 30, 0, 255)
    Image.fromarray(pixels).save(tmp_path / "b.png")
    block = texture(tmp_path / "b.png")
    assert block[256, 100, 0] == pytest.approx(1)
    assert block[256, 400, 0] == pytest.approx(0.5, abs=0.01)


@pytest.mark.parametrize("color", [(0, 0, 0, 128), (200, 30, 90, 128)])
def test_png_block_keeps_transparency(tmp_path: Path, color: tuple[int, ...]) -> None:
    block = texture(save_png(tmp_path / "b.png", color))
    # Premultiplied: a white block at half opacity has grey equal to alpha.
    assert block == pytest.approx(128 / 255, abs=1e-5)


def test_svg_block_is_sharp_and_transparent_outside(tmp_path: Path) -> None:
    (tmp_path / "b.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 8 4">'
        '<rect width="4" height="4" fill="#024"/></svg>'
    )
    block = texture(tmp_path / "b.svg")
    assert block.shape == (TEXTURE_SIZE, TEXTURE_SIZE, 2)
    # 8 x 4 units fill the width; an enlarged 8 px picture would have a blurred edge at 256.
    assert (block[128:384, :256] == 1).all()
    assert (block[:, 256:] == 0).all()
    assert (block[:128] == 0).all()


@pytest.mark.parametrize("depth", [500, 2000])
def test_svg_that_crashes_resvg_is_an_input_error(tmp_path: Path, depth: int) -> None:
    path = tmp_path / "deep.svg"
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9">{"<g>" * depth}'
        f'<path d="M0 0H9V9z"/>{"</g>" * depth}</svg>'
    )
    with pytest.raises(InputError, match="deep.svg.*: it is too complex to draw"):
        load_target(path, 64)


def test_svg_drawing_has_a_time_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        images, "DRAW_SVG", images.DRAW_SVG.replace("alarm(30)", "alarm(1)\nwhile True: pass")
    )
    with pytest.raises(InputError, match="landscape.svg.*takes longer than 30 seconds"):
        load_target(LANDSCAPE, 64)


def test_svg_physical_units_are_read(tmp_path: Path) -> None:
    (tmp_path / "ink.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="80mm" height="40mm" viewBox="0 0 80 40">'
        '<rect width="80" height="40"/></svg>'
    )
    assert load_target(tmp_path / "ink.svg", 64).shape == (32, 64, 3)


@pytest.mark.parametrize(
    ("name", "covered"),
    [
        ("circle", np.pi / 4),
        ("square", 1),
        ("triangle-equilateral", 0.435),
        ("triangle-narrow", 0.2),
        ("triangle-right", 0.5),
    ],
)
def test_sample_blocks_have_the_right_shape(name: str, covered: float) -> None:
    alpha = texture(SAMPLES / "blocks" / f"{name}.svg")[..., 1]
    assert alpha.max() == 1
    assert alpha.mean() == pytest.approx(covered, abs=0.01)


def test_colors_come_from_target_or_are_random() -> None:
    target = np.zeros((40, 60, 3), np.float32)
    target[:, 30:] = (0.2, 0.4, 0.6)
    from_target, at_random = (
        random_individual(
            Settings(block_count=500, colors_from_target=mode), 3, target, np.random.default_rng(1)
        )
        for mode in (True, False)
    )
    expected = np.where(from_target[:, 1:2] < 0.5, 0, [[0.2, 0.4, 0.6]])
    assert from_target[:, RED : BLUE + 1] == pytest.approx(expected)
    tints = at_random[:, RED : BLUE + 1]
    assert len(np.unique(tints)) > 1000
    assert tints.min() >= 0 and tints.max() <= 1


def test_block_sizes_stay_in_range() -> None:
    scales = random_individual(
        Settings(), 1, np.zeros((320, 640, 3), np.float32), np.random.default_rng(1)
    )[:, SCALE]
    assert scales.min() == pytest.approx(3 / 640, rel=0.05)
    assert scales.max() == pytest.approx(0.12, rel=0.05)


def test_render_places_tints_and_only_touches_the_block(tmp_path: Path) -> None:
    target = np.full((64, 128, 3), 0.5, np.float32)
    renderer = CpuRenderer(target, load_blocks([save_png(tmp_path / "b.png", (9, 9, 9, 255))]))
    picture = renderer.render(gene(0.25, 0.5, 0.25, opacity=0.5), 128, 64)[0]
    # A 32 px square centered on (32, 32).
    assert picture[16:48, 16:48] == pytest.approx(
        np.broadcast_to([0.75, 0.25, 0.25], (32, 32, 3)), abs=1e-6
    )
    picture[16:48, 16:48] = 0.5
    assert (picture == 0.5).all()


def test_block_can_keep_its_colors(tmp_path: Path) -> None:
    # Dark, half transparent and different on each side, so that any grey step would show.
    pixels = np.zeros((64, 32, 4), np.uint8)
    pixels[:32], pixels[32:] = (100, 20, 0, 255), (0, 40, 90, 128)
    path = tmp_path / "b.png"
    Image.fromarray(pixels).save(path)
    renderer = CpuRenderer(np.full((64, 64, 3), 0.5, np.float32), load_blocks([path], None, [path]))
    picture = renderer.render(gene(0.5, 0.5, 1, opacity=0.5), 64, 64)[0]
    for rows, color, alpha in (
        (slice(0, 31), (100, 20, 0), 0.5),
        (slice(33, 64), (0, 40, 90), 0.5 * 128 / 255),
    ):
        expected = np.array(color) / 255 * alpha + 0.5 * (1 - alpha)
        assert picture[rows, 17:47] == pytest.approx(
            np.broadcast_to(expected, picture[rows, 17:47].shape), abs=1e-5
        )
    # Not stretched to a square.
    assert (picture[:, :15] == 0.5).all() and (picture[:, 49:] == 0.5).all()


@pytest.mark.parametrize("scale", [1 / 128, 0.1, 0.7])
def test_kept_colors_have_clean_edges_at_every_size(tmp_path: Path, scale: float) -> None:
    # Transparent pixels hold green, which must not leak into the edge of a red circle.
    y, x = np.mgrid[-1:1:200j, -1:1:200j]
    pixels = np.full((200, 200, 4), (0, 255, 0, 0), np.uint8)
    pixels[x**2 + y**2 < 0.8] = (255, 0, 0, 255)
    path = tmp_path / "b.png"
    Image.fromarray(pixels).save(path)
    renderer = CpuRenderer(np.ones((512, 512, 3), np.float32), load_blocks([path], None, [path]))
    picture = renderer.render(gene(0.5, 0.5, scale, rotation=0.5), 512, 512)[0]
    # Red over white leaves red at 1 and fades green and blue alike.
    assert picture[..., 0] == pytest.approx(1, abs=1e-5)
    assert picture[..., 1] == pytest.approx(picture[..., 2], abs=1e-5)
    assert picture[..., 1].min() < 0.1


def test_genes_are_drawn_in_order(tmp_path: Path) -> None:
    blocks = load_blocks([save_png(tmp_path / "b.png", (255, 255, 255, 255))])
    population = np.concatenate([gene(0.5, 0.5, 0.5), gene(0.5, 0.5, 0.5)], axis=1)
    population[0, 1, RED : BLUE + 1] = (0, 0, 1)
    picture = CpuRenderer(np.zeros((32, 32, 3), np.float32), blocks).render(population, 32, 32)[0]
    assert picture[16, 16] == pytest.approx([0, 0, 1])


def test_rotation_is_clockwise(tmp_path: Path) -> None:
    pixels = np.zeros((64, 64, 4), np.uint8)
    pixels[:32] = 255
    Image.fromarray(pixels).save(tmp_path / "top_half.png")
    renderer = CpuRenderer(
        np.zeros((64, 64, 3), np.float32), load_blocks([tmp_path / "top_half.png"])
    )
    red = renderer.render(gene(0.5, 0.5, 1, rotation=np.pi / 2), 64, 64)[0, ..., 0]
    assert red[:, 34:].min() == pytest.approx(1, abs=1e-5)
    assert red[:, :30].max() == pytest.approx(0, abs=1e-5)


def test_genes_give_the_same_picture_at_any_size() -> None:
    target = load_target(LANDSCAPE, 640)
    renderer = CpuRenderer(target, load_blocks(TRIANGLES))
    population = random_individual(
        Settings(block_count=300, min_block_px=20), 3, target, np.random.default_rng(1)
    )[np.newaxis]
    small = renderer.render(population, 320, 213)[0]
    large = Image.fromarray(
        (renderer.render(population, 1280, 852)[0] * 255).round().astype(np.uint8)
    ).resize((320, 213), Image.Resampling.BOX)
    assert np.abs(np.asarray(large) / 255 - small).mean() < 0.01


def test_similarity_scale() -> None:
    target = load_target(LANDSCAPE, 128)
    renderer = CpuRenderer(target, load_blocks(TRIANGLES))
    assert similarity(target, target, renderer.background) == 1
    assert similarity(1 - target, target, renderer.background) == 0
    # A fully see-through block leaves the plain background.
    assert renderer.score(gene(0.5, 0.5, 0.1, opacity=0)) == pytest.approx([0], abs=1e-6)


def test_similarity_of_single_color_target() -> None:
    target = np.full((9, 7, 3), 0.3, np.float32)
    renderer = CpuRenderer(target, load_blocks(TRIANGLES))
    assert renderer.score(gene(0.5, 0.5, 0.5, opacity=0))[0] == 1
    assert renderer.score(gene(0.5, 0.5, 0.5))[0] == 0


@pytest.mark.parametrize(
    "change",
    [
        {"block_count": 0},
        {"resolution": 5},
        {"min_block_px": 0},
        {"min_block_px": 100},
        {"max_block_fraction": 1.5},
        {"max_block_fraction": float("nan")},
        {"seed": -1},
        {"islands": 0},
        {"islands": 101},
        {"population": 0},
        {"migration_interval": 0},
        {"generations": 0},
        {"mutated_genes": 0},
        {"mutated_genes": 6, "block_count": 5},
    ],
    ids=str,
)
def test_bad_settings_are_rejected(change: dict[str, float]) -> None:
    with pytest.raises(InputError):
        Settings(**change)


@pytest.mark.parametrize("extra", [[], ["--random-colors"]], ids=["target", "random"])
def test_command_writes_a_repeatable_picture(tmp_path: Path, extra: list[str]) -> None:
    outputs = [tmp_path / "a.png", tmp_path / "b.png"]
    for output in outputs:
        argv = [str(LANDSCAPE), *map(str, TRIANGLES), "-o", str(output), "--generations", "20"]
        assert main([*argv, *extra]) == 0
    with Image.open(outputs[0]) as picture:
        assert picture.size == (640, 427)
    assert outputs[0].read_bytes() == outputs[1].read_bytes()


@pytest.mark.parametrize(
    ("names", "kept"),
    [
        (None, []),
        ([], [0, 1, 2]),
        (["b.png"], [1, 2]),
        (["one/b.png"], [1]),
        (["one/a.png", "two/b.png"], [0, 2]),
        (["one/../two/b.png"], [2]),
        (["one/a.png", "--keep-colors", "two/b.png"], [0, 2]),
    ],
)
def test_command_keeps_colors_of_chosen_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: list[str] | None, kept: list[int]
) -> None:
    monkeypatch.chdir(tmp_path)
    blocks = ["one/a.png", "one/b.png", "two/b.png"]
    for path in map(Path, blocks):
        path.parent.mkdir(exist_ok=True)
        save_png(path, (200, 0, 0, 255), (8, 8))
    options = "--generations 1 --resolution 32 --block-count 5".split()
    chosen = [] if names is None else ["--keep-colors", *names]
    assert main([str(LANDSCAPE), *blocks, "-o", "a.png", *options, *chosen]) == 0
    own_colors = checkpoint.load().renderer.blocks.own_colors
    assert np.flatnonzero(own_colors).tolist() == kept


def test_command_explains_bad_input(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"\x89PNG\r\n\x1a\nnot really")
    clear = save_png(tmp_path / "clear.png", (0, 0, 0, 0))
    good = save_png(tmp_path / "good.png", (9, 9, 9, 255))
    # A rotated photo with text where its metadata needs a number.
    broken_exif = tmp_path / "exif.jpg"
    Image.new("RGB", (8, 8)).save(
        broken_exif,
        exif=b"Exif\0\0II*\0"
        + struct.pack("<IHHHIHHHHI4sI", 8, 2, 274, 3, 1, 6, 0, 297, 2, 3, b"hi", 0),
    )
    locked = tmp_path / "locked"
    locked.mkdir(mode=0)
    out = str(tmp_path / "out.png")
    folder = tmp_path / "folder.png"
    folder.mkdir()
    cases = [
        (["missing.png", str(good), "-o", out], "File not found: missing.png"),
        (
            [str(good), str(good), "-o", out, "--keep-colors", "good.png", "other.png"],
            "Cannot keep the colors of other.png: it is not one of the blocks",
        ),
        ([str(corrupt), str(good), "-o", out], "Cannot read"),
        ([str(broken_exif), str(good), "-o", out], "Cannot read"),
        ([str(locked / "a.png"), str(good), "-o", out], "Permission denied"),
        ([str(good), str(clear), "-o", out], "fully transparent"),
        ([str(good), str(good), "-o", out, "--block-count", "0"], "Block count must be"),
        ([str(good), str(good), "-o", str(good)], "overwrite an input"),
        ([str(good), str(good), "-o", str(tmp_path / "GOOD.png")], "overwrite an input"),
        ([str(good), str(good), "-o", str(tmp_path / "out.jpg")], "must be a .png"),
        ([str(good), str(good), "-o", str(tmp_path / "no" / "out.png")], "Cannot write"),
        ([str(good), str(good), "-o", str(folder)], "it is a folder"),
        ([str(good), str(good), "-o", out, "--output-size", "5000"], "Output size must be"),
    ]
    for argv, message in cases:
        caplog.clear()
        assert main(argv) == 1
        assert [record.levelno for record in caplog.records] == [logging.ERROR]
        assert message in caplog.text


def test_cancelled_loading_reads_no_more_files(tmp_path: Path) -> None:
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(InputError, match="stopped"):
        load_blocks([save_png(tmp_path / "block.png", (9, 9, 9, 255))], cancel)
