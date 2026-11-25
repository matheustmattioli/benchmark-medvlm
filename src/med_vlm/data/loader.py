import os
from typing import Callable

from datasets import Image, concatenate_datasets, load_dataset
from PIL import Image as PILImage

import med_vlm.enums
from med_vlm.data.normalizer import build_normalizer

# Individual datasets that compose the COMBINED virtual dataset
_INDIVIDUAL_DATASETS = [
    med_vlm.enums.DatasetName.SLAKE,
    med_vlm.enums.DatasetName.VQA_MED,
    med_vlm.enums.DatasetName.PATH_VQA,
    med_vlm.enums.DatasetName.VQA_RAD,
]

# Maps the canonical split name to the actual split available on HuggingFace.
# Some datasets only have train/test (no validation split).
_SPLIT_MAP: dict[med_vlm.enums.DatasetName, dict[str, str]] = {
    med_vlm.enums.DatasetName.SLAKE: {
        "train": "train",
        "validation": "validation",
        "test": "test",
    },
    med_vlm.enums.DatasetName.VQA_MED: {
        "train": "train",
        "validation": "test",
        "test": "test",
    },
    med_vlm.enums.DatasetName.PATH_VQA: {
        "train": "train",
        "validation": "test",
        "test": "test",
    },
    med_vlm.enums.DatasetName.VQA_RAD: {
        "train": "train",
        "validation": "test",
        "test": "test",
    },
    # Kvasir-VQA-x1 has train and test splits only (no validation).
    # The `image` column is dtype "string" (path), so we cast it to Image
    # after loading so the normalizer receives PIL objects like all other datasets.
    med_vlm.enums.DatasetName.KVASIR_VQA: {
        "train": "train",
        "validation": "test",
        "test": "test",
    },
}


def _normalize(
    ds, preprocessor: Callable[[PILImage.Image], PILImage.Image] | None = None
):
    normalizer = build_normalizer(
        image_key="image",
        question_key="question",
        answers_key="answer",
        id_key=None,
        preprocessor=preprocessor,
    )
    return ds.map(
        normalizer, remove_columns=ds.column_names, num_proc=min(os.cpu_count() or 1, 8)
    )


def load_dataset_by_enum(
    dataset_enum: med_vlm.enums.DatasetName,
    split: str = "train",
    preprocessor: Callable[[PILImage.Image], PILImage.Image] | None = None,
):
    """Loads a dataset based on the provided enum value and applies a normalization
    function to it.

    When ``dataset_enum`` is :attr:`~med_vlm.enums.DatasetName.COMBINED` all four
    individual medical VQA datasets are loaded (with appropriate split fallbacks) and
    concatenated into a single dataset.

    Args:
        dataset_enum: Which dataset (or COMBINED) to load.
        split: Canonical split name – ``"train"``, ``"validation"``, or ``"test"``.
        preprocessor: Optional image preprocessor applied after RGB conversion.
            Pass an :class:`~med_vlm.data.preprocessor.ImagePreprocessor` instance
            to enable CLAHE / denoising.
    """
    if dataset_enum == med_vlm.enums.DatasetName.COMBINED:
        parts = []
        for name in _INDIVIDUAL_DATASETS:
            actual_split = _SPLIT_MAP[name].get(split, split)
            try:
                ds = load_dataset(name.value, split=actual_split)
                parts.append(_normalize(ds, preprocessor=preprocessor))
            except Exception as e:
                import warnings

                warnings.warn(
                    f"Failed to load dataset {name.value!r}"
                    f" (split={actual_split!r}): {e}"
                )
        if not parts:
            raise ValueError(
                f"No datasets could be loaded for COMBINED split='{split}'"
            )
        return concatenate_datasets(parts)

    ds = load_dataset(dataset_enum.value, split=split)
    # Kvasir-VQA-x1 stores images as string paths (dtype "string") rather than
    # embedded PIL images.  Cast the column so the datasets library decodes each
    # path into a PIL Image before the normalizer runs.
    if dataset_enum == med_vlm.enums.DatasetName.KVASIR_VQA:
        ds = ds.cast_column("image", Image())
    return _normalize(ds, preprocessor=preprocessor)
