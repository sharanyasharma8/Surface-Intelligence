import csv
from pathlib import Path

from PIL import Image

from surface_intelligence.evaluation.condition_review import write_condition_review


def test_condition_review_creates_sheets_and_tag_template(tmp_path):
    samples = []
    for index in range(3):
        image_path = tmp_path / f"room_{index}.jpg"
        Image.new("RGB", (64, 48), (index * 40, 80, 120)).save(image_path)
        samples.append((image_path, f"room_{index}.jpg"))

    output = tmp_path / "review"
    pages = write_condition_review(samples, output, per_page=2)

    assert len(pages) == 2
    assert all(Path(path).is_file() for path in pages)
    with (output / "condition_tags.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["filename"] for row in rows] == [
        "room_0.jpg", "room_1.jpg", "room_2.jpg"
    ]
