# pip install pillow pillow-heif numpy

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from pillow_heif import register_heif_opener


ASCII_RAMP = " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
FRAME_RATE = 30
STAGE_ONE_SECONDS = 3.6
STAGE_TWO_SECONDS = 4.0
STAGE_THREE_SECONDS = 1.2
TOTAL_SECONDS = STAGE_ONE_SECONDS + STAGE_TWO_SECONDS + STAGE_THREE_SECONDS


def load_portrait() -> Image.Image:
    register_heif_opener()
    image_path = Path("./IMG.jpg")
    if not image_path.is_file():
        raise FileNotFoundError(f"Expected the input image at {image_path.resolve()}")

    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    image = ImageOps.autocontrast(image, cutoff=1)
    image = ImageEnhance.Contrast(image).enhance(1.2)
    return ImageEnhance.Sharpness(image).enhance(1.6)


def fitted_size(image: Image.Image, columns: int, rows: int) -> tuple[int, int]:
    return max(1, columns - 1), max(1, rows)


def build_target(
    image: Image.Image, columns: int, terminal_rows: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    usable_rows = max(1, terminal_rows - 1)
    width, height = fitted_size(image, columns, usable_rows)
    resized = image.resize((width, height), Image.Resampling.LANCZOS)
    colors = np.asarray(resized, dtype=np.uint8)
    luminance = (
        colors[..., 0] * 0.2126
        + colors[..., 1] * 0.7152
        + colors[..., 2] * 0.0722
    )
    glyph_indices = np.clip(
        (luminance / 255.0 * (len(ASCII_RAMP) - 1)).astype(np.intp),
        0,
        len(ASCII_RAMP) - 1,
    )
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    center_x = (width - 1) / 2.0
    center_y = (height - 1) / 2.0
    radial_distance = np.sqrt(
        ((xx - center_x) / max(1.0, center_x)) ** 2
        + ((yy - center_y) / max(1.0, center_y)) ** 2
    )
    radial_distance /= max(float(radial_distance.max()), 1.0)
    return colors, glyph_indices, radial_distance, width, height


def _rgb_escape(color: np.ndarray) -> str:
    red, green, blue = (int(channel) for channel in color)
    return f"\033[38;2;{red};{green};{blue}m"


def _render_ascii(
    output: list[str],
    colors: np.ndarray,
    glyph_indices: np.ndarray,
    columns: int,
    terminal_rows: int,
) -> None:
    height, width, _ = colors.shape
    usable_rows = max(1, terminal_rows - 1)
    image_rows = height
    top = max(0, (usable_rows - image_rows) // 2)
    left = max(0, (columns - width) // 2)

    for row in range(usable_rows):
        if top <= row < top + image_rows:
            image_row = row - top
            output.append(" " * left)
            for column in range(width):
                output.append(_rgb_escape(colors[image_row, column]))
                output.append(ASCII_RAMP[glyph_indices[image_row, column]])
        output.append("\033[0m\033[K")
        if row < usable_rows - 1:
            output.append("\n")


def _screen_prefix() -> list[str]:
    return ["\033[H"]


def _finish_screen(output: list[str], terminal_rows: int) -> str:
    output.append(f"\033[{terminal_rows};1H")
    return "".join(output)


def render_final_frame(
    colors: np.ndarray,
    glyph_indices: np.ndarray,
    columns: int,
    terminal_rows: int,
) -> str:
    output = _screen_prefix()
    _render_ascii(output, colors, glyph_indices, columns, terminal_rows)
    return _finish_screen(output, terminal_rows)


def render_reveal_frame(
    colors: np.ndarray,
    glyph_indices: np.ndarray,
    radial_distance: np.ndarray,
    noise_colors: np.ndarray,
    noise_glyphs: np.ndarray,
    columns: int,
    terminal_rows: int,
    elapsed: float,
) -> str:
    height, width, _ = colors.shape
    final_start = STAGE_ONE_SECONDS + STAGE_TWO_SECONDS

    if elapsed < STAGE_ONE_SECONDS:
        progress = elapsed / STAGE_ONE_SECONDS
        eased_progress = progress * progress * (3.0 - 2.0 * progress)
        locked = radial_distance <= eased_progress
        frame_glyphs = np.where(locked, glyph_indices, noise_glyphs)
        frame_colors = np.where(locked[..., None], colors, noise_colors // 5)
    elif elapsed < final_start:
        progress = (elapsed - STAGE_ONE_SECONDS) / STAGE_TWO_SECONDS
        sweep_position = progress * 1.2 - 0.1
        x_progress = np.broadcast_to(
            np.linspace(0.0, 1.0, width, dtype=np.float32), (height, width)
        )
        blend = np.clip((sweep_position - x_progress + 0.08) / 0.16, 0.0, 1.0)
        blend = blend * blend * (3.0 - 2.0 * blend)
        frame_glyphs = glyph_indices
        frame_colors = colors.astype(np.float32) * (0.18 + 0.82 * blend[..., None])

        glow = np.exp(-((x_progress - sweep_position) / 0.045) ** 2)
        luminance = (
            colors[..., 0] * 0.2126
            + colors[..., 1] * 0.7152
            + colors[..., 2] * 0.0722
        )
        highlight_mask = np.clip((luminance - 80.0) / 175.0, 0.0, 1.0)
        frame_colors += (
            glow[..., None] * highlight_mask[..., None] * np.array([45, 50, 75])
        )
        frame_colors = np.clip(frame_colors, 0, 255).astype(np.uint8)
    else:
        settle = np.clip((elapsed - final_start) / STAGE_THREE_SECONDS, 0.0, 1.0)
        frame_glyphs = glyph_indices
        frame_colors = colors.astype(np.float32).copy()
        if settle < 1.0:
            x_progress = np.broadcast_to(
                np.linspace(0.0, 1.0, width, dtype=np.float32), (height, width)
            )
            glow_position = 1.0 - settle
            glow = np.exp(-((x_progress - glow_position) / 0.06) ** 2)
            frame_colors += glow[..., None] * (1.0 - settle) * np.array([20, 24, 40])
        frame_colors = np.clip(frame_colors, 0, 255).astype(np.uint8)
    output = _screen_prefix()
    _render_ascii(
        output,
        frame_colors.astype(np.uint8),
        frame_glyphs,
        columns,
        terminal_rows,
    )
    return _finish_screen(output, terminal_rows)


def animate() -> None:
    if not sys.stdout.isatty():
        raise RuntimeError("Run this script in the VS Code integrated terminal.")

    image = load_portrait()
    terminal = shutil.get_terminal_size()
    columns = max(1, terminal.columns)
    terminal_rows = max(2, terminal.lines)
    colors, glyph_indices, radial_distance, width, height = build_target(
        image, columns, terminal_rows
    )
    rng = np.random.default_rng(42)
    noise_colors = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    noise_glyphs = rng.integers(0, len(ASCII_RAMP), size=(height, width))
    final_frame = render_final_frame(
        colors, glyph_indices, columns, terminal_rows
    )

    sys.stdout.write("\033[?25l\033[2J")
    sys.stdout.flush()
    started_at = time.monotonic()
    try:
        frame_count = int(round(TOTAL_SECONDS * FRAME_RATE))
        for frame_number in range(frame_count):
            elapsed = min(frame_number / FRAME_RATE, TOTAL_SECONDS)
            frame = render_reveal_frame(
                colors,
                glyph_indices,
                radial_distance,
                noise_colors,
                noise_glyphs,
                columns,
                terminal_rows,
                elapsed,
            )
            sys.stdout.write(frame)
            sys.stdout.flush()
            next_frame = started_at + (frame_number + 1) / FRAME_RATE
            time.sleep(max(0.0, next_frame - time.monotonic()))

        sys.stdout.write(final_frame)
        sys.stdout.flush()
    except KeyboardInterrupt:
        sys.stdout.write(final_frame)
        sys.stdout.flush()
    finally:
        sys.stdout.write("\033[0m\033[?25h")
        sys.stdout.flush()


if __name__ == "__main__":
    try:
        animate()
    except KeyboardInterrupt:
        pass
