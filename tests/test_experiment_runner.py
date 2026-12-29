import pytest

from surface_intelligence.data.sampling import sample_subset


class NamedDataset:
    def __init__(self, count):
        self.values = list(range(count))
        self.images = [{"file_name": f"room_{index:03d}.jpg"} for index in range(count)]

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return self.values[index]


def test_sample_subset_is_deterministic_and_keeps_filenames():
    dataset = NamedDataset(20)

    first = sample_subset(dataset, 5, seed=42)
    second = sample_subset(dataset, 5, seed=42)

    assert first.indices == second.indices
    assert len(first) == 5
    assert [item["file_name"] for item in first.images] == [
        dataset.images[index]["file_name"] for index in first.indices
    ]


def test_sample_subset_without_limit_returns_original_dataset():
    dataset = NamedDataset(10)

    assert sample_subset(dataset, None, seed=42) is dataset


def test_sample_subset_limit_larger_than_dataset_uses_all_images():
    dataset = NamedDataset(4)

    subset = sample_subset(dataset, 20, seed=42)

    assert len(subset) == 4
    assert len(subset.images) == 4


def test_sample_subset_rejects_non_positive_limit():
    with pytest.raises(ValueError, match="positive"):
        sample_subset(NamedDataset(5), 0, seed=42)
