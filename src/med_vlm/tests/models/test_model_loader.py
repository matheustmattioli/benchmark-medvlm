from unittest.mock import patch

import pytest

import med_vlm.enums
from med_vlm.models.loader import load_model_bundle
from med_vlm.models.registry import ModelBundle


def test_load_model_bundle_success(mock_model_config):
    with patch(
        "med_vlm.models.loader.MODEL_REGISTRY",
        {med_vlm.enums.ModelName.BLIP: mock_model_config},
    ):
        result = load_model_bundle(med_vlm.enums.ModelName.BLIP)

        assert isinstance(result, ModelBundle)
        assert result.model is not None
        assert result.processor is not None


def test_load_model_bundle_no_tokenizer(mock_model_config):
    mock_model_config.tokenizer_cls = None

    with patch(
        "med_vlm.models.loader.MODEL_REGISTRY",
        {med_vlm.enums.ModelName.BLIP: mock_model_config},
    ):
        result = load_model_bundle(med_vlm.enums.ModelName.BLIP)

        assert result.tokenizer is None
        assert result.model is not None


def test_load_model_bundle_missing_from_registry(mock_model_config):
    with patch("med_vlm.models.loader.MODEL_REGISTRY", {}):
        with pytest.raises(KeyError):
            load_model_bundle(med_vlm.enums.ModelName.BLIP)
    with pytest.raises(ValueError):
        load_model_bundle(med_vlm.enums.ModelName("BERT"))


def test_load_model_bundle_caching(mock_model_config):
    with patch(
        "med_vlm.models.loader.MODEL_REGISTRY",
        {med_vlm.enums.ModelName.BLIP: mock_model_config},
    ):
        r1 = load_model_bundle(med_vlm.enums.ModelName.BLIP)
        r2 = load_model_bundle(med_vlm.enums.ModelName.BLIP)

        assert r1 is r2
