"""Create contact sheets for manual room-condition review."""

import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def write_condition_review(
    samples: list[tuple[str | Path, str]],
    output_dir: str | Path,
    per_page: int = 16,
) -> list[str]:
    """Create contact sheets and a blank condition-tag CSV.

    Each sample is a pair of (image path, dataset-relative filename).
    The images are for internal review and are not copied into the source repo.
    """
    if per_page < 1:
        raise ValueError("per_page must be positive")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = math.ceil(math.sqrt(per_page))
    rows = math.ceil(per_page / columns)
    cell_width = 256
    image_height = 156
    caption_height = 32
    cell_height = image_height + caption_height
    pages = []

    for page_start in range(0, len(samples), per_page):
        page_samples = samples[page_start:page_start + per_page]
        canvas = Image.new(
            "RGB", (columns * cell_width, rows * cell_height), "white"
        )
        draw = ImageDraw.Draw(canvas)

        for page_index, (image_path, filename) in enumerate(page_samples):
            with Image.open(image_path) as source:
                image = source.convert("RGB")
            thumbnail = ImageOps.contain(
                image, (cell_width - 12, image_height - 8), Image.Resampling.LANCZOS
            )
            column = page_index % columns
            row = page_index // columns
            left = column * cell_width
            top = row * cell_height
            image_left = left + (cell_width - thumbnail.width) // 2
            image_top = top + (image_height - thumbnail.height) // 2
            canvas.paste(thumbnail, (image_left, image_top))
            label = f"{page_start + page_index:03d}  {Path(filename).name}"
            draw.text((left + 5, top + image_height + 5), label[:38], fill="black")

        page_number = len(pages) + 1
        page_path = output_dir / f"contact-sheet-{page_number:03d}.jpg"
        canvas.save(page_path, quality=88, optimize=True)
        pages.append(str(page_path))

    csv_path = output_dir / "condition_tags.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "conditions"])
        for _, filename in samples:
            writer.writerow([filename, ""])

    return pages
