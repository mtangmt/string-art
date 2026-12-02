import cv2
import numpy as np
import pytest

import stringart as sa
from stringart.export import peg_template_svg, sequence_text
from stringart.preprocess import crop_to_aspect
from stringart.solver import target_coverage
from stringart.weights import ellipse_mask


@pytest.mark.parametrize("shape", sa.SHAPES)
def test_pegs_on_board_edge(shape):
    b = sa.Board(shape, 200, 120, 100)
    pts = b.peg_positions_mm()
    w, h = b.size_mm
    assert pts.shape == (100, 2)
    assert (pts >= -1e-9).all() and (pts[:, 0] <= w + 1e-9).all() and (pts[:, 1] <= h + 1e-9).all()
    if shape == "circle":
        assert np.allclose(np.hypot(pts[:, 0] - w / 2, pts[:, 1] - h / 2), w / 2)


def test_valid_pairs_excludes_neighbours_and_same_edge():
    v = sa.Board("circle", 200, 200, 100).valid_pairs(min_gap=5)
    assert v[0, 50] and not v[0, 4] and not v[0, 96] and not v[0, 0]
    assert (v == v.T).all()
    b = sa.Board("square", 200, 200, 80)  # 20 pegs per side, pegs 0..20 on the top edge
    v = b.valid_pairs(min_gap=1)
    assert not v[2, 15]  # both on top edge
    assert v[2, 50]      # top to bottom


def test_crop_aspect_and_zoom():
    from PIL import Image
    img = Image.new("RGB", (400, 300))
    assert crop_to_aspect(img, 1.0).size == (300, 300)
    assert crop_to_aspect(img, 1.0, zoom=2).size == (150, 150)
    assert crop_to_aspect(img, 2.0, offset_x=1, offset_y=1).size == (400, 200)


def test_ellipse_mask_and_weights():
    m = ellipse_mask((100, 100), sa.Ellipse(0.5, 0.5, 0.2, 0.2), feather=0)
    assert m[50, 50] == 1 and m[0, 0] == 0
    board = sa.Board("circle", 100, 100, 50)
    img = np.ones((100, 100), np.float32)
    w = sa.weight_map(img, board.mask((100, 100)), face=sa.Ellipse(0.5, 0.5, 0.2, 0.2), face_weight=3)
    assert w[50, 50] == pytest.approx(3) and w[0, 0] == 0


def test_target_coverage_white_is_zero():
    t = target_coverage(np.array([[1.0, 0.0]], np.float32), np.ones((1, 2), np.float32))
    assert t[0, 0] == 0 and t[0, 1] > 2


def test_solver_draws_through_dark_features():
    board = sa.Board("circle", 250, 250, 200)
    img = np.ones((300, 300), np.float32)
    cv2.circle(img, (100, 120), 20, 0.0, -1)
    cv2.circle(img, (200, 120), 20, 0.0, -1)
    w = sa.weight_map(img, board.mask((300, 300)))
    r = sa.solve(board, img, w, n_lines=300, penalty=1.0)
    assert r.sequence[0] == 0 and 0 < r.n_lines <= 300
    assert r.useful_lines() < r.n_lines  # strict penalty runs out of useful lines on a sparse target
    out = sa.render(r, long_side_px=300, show_pegs=False).astype(float)
    assert out[120, 100] < out[250, 150] - 40  # feature much darker than the empty area
    assert r.thread_length_mm() > 0


def test_scores_fall_as_image_fills_in():
    board = sa.Board("circle", 250, 250, 160)
    _, xx = np.mgrid[0:200, 0:200]
    img = (xx / 199.0).astype(np.float32)  # dark-to-light ramp
    r = sa.solve(board, img, sa.weight_map(img, board.mask((200, 200))), n_lines=400, penalty=1.0)
    assert np.isfinite(r.scores).all()
    assert r.scores[:20].mean() > r.scores[-20:].mean()


def test_exports():
    board = sa.Board("square", 200, 200, 80)
    img = np.full((100, 100), 0.5, np.float32)
    r = sa.solve(board, img, sa.weight_map(img, board.mask((100, 100))), n_lines=50)
    txt = sequence_text(r)
    assert "80 pegs" in txt and txt.count("\n") > 5
    svg = peg_template_svg(r)
    assert svg.startswith("<svg") and svg.count("<circle") == 80


def test_export_round_trip(tmp_path):
    from PIL import Image
    from stringart.export import export, list_exports, load_sequence
    board = sa.Board("circle", 200, 200, 90)
    img = np.full((100, 100), 0.4, np.float32)
    r = sa.solve(board, img, sa.weight_map(img, board.mask((100, 100))), n_lines=80)
    out = export(r, tmp_path / "x-20260101-000000", lines=60, settings={"pegs": 90},
                 photo=Image.new("RGB", (10, 10)))
    assert (out / "photo.png").exists()
    assert np.array_equal(load_sequence(out), r.sequence[:61])
    assert list_exports(tmp_path) == [out]


def test_effort_estimate():
    from stringart.effort import estimate
    e = estimate(lines=4800, pegs=240, thread_m=1200, pace=8, pin_seconds=15)
    assert e.string_hours == pytest.approx(10) and e.pin_hours == pytest.approx(1)
    assert e.level == "A weekend project" and e.spools == 3
    assert estimate(100, 50, 10).level.startswith("Quick")
