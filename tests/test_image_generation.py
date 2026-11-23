import base64
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from app.errors import AppError
from app.flux import MAX_REFERENCES, FluxImageStrategy
from app.image_generation import ImageGenerationStrategy, ModelUnavailable, create_image_generator
from app.openai_image import OpenAIImageStrategy
from app.storage import load_image, png_bytes
from config import Config


def test_openai_edit_sends_ordered_references_and_decodes_image():
    config = SimpleNamespace(IMAGE_GENERATION_PROVIDER="openai", OPENAI_API_KEY="test",
                             OPENAI_IMAGE_MODEL=Config.OPENAI_IMAGE_MODEL, OPENAI_IMAGE_TIMEOUT=240)
    client = create_image_generator(config)
    assert isinstance(client, OpenAIImageStrategy)
    room, product = [Image.new("RGB", (4, 3), c) for c in ("red", "blue")]
    client.session = Mock()
    client.session.post.return_value.json.return_value = {
        "data": [{"b64_json": base64.b64encode(png_bytes(room)).decode()}]}
    result = client.generate("Furnish the room", [room, product], aspect_ratio="4:3")
    kwargs = client.session.post.call_args.kwargs
    assert kwargs["data"]["size"] == "1536x1152"
    assert kwargs["data"]["model"] == config.OPENAI_IMAGE_MODEL
    assert [load_image(file[1]).getpixel((0, 0)) for key, file in kwargs["files"]] == [
        (255, 0, 0), (0, 0, 255)]
    assert result.tobytes() == room.tobytes()
    config.IMAGE_GENERATION_PROVIDER = "flux"
    assert isinstance(create_image_generator(config), FluxImageStrategy)


def _config(**overrides):
    values = dict(IMAGE_GENERATION_PROVIDER="openai", OPENAI_API_KEY="test",
                  OPENAI_IMAGE_MODEL=Config.OPENAI_IMAGE_MODEL, OPENAI_IMAGE_TIMEOUT=240,
                  FLUX_API_KEY="test", FLUX_REFERENCE_MAX_EDGE=1024, FLUX_OUTPUT_FORMAT="png")
    values.update(overrides)
    return SimpleNamespace(**values)


def test_both_providers_share_the_strategy_interface():
    for provider in ("openai", "flux"):
        strategy = create_image_generator(_config(IMAGE_GENERATION_PROVIDER=provider))
        assert isinstance(strategy, ImageGenerationStrategy)
        assert strategy.name == provider


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError, match="flux, openai"):
        create_image_generator(_config(IMAGE_GENERATION_PROVIDER="midjourney"))


@pytest.mark.parametrize("provider,key", [("openai", "OPENAI_API_KEY"), ("flux", "FLUX_API_KEY")])
def test_unconfigured_strategy_raises_before_any_request(provider, key):
    strategy = create_image_generator(_config(IMAGE_GENERATION_PROVIDER=provider, **{key: None}))
    strategy.session = Mock()
    with pytest.raises(ModelUnavailable):
        strategy.generate("prompt")
    strategy.session.post.assert_not_called()


def test_openai_rejects_flux_only_options():
    strategy = create_image_generator(_config())
    strategy.session = Mock()
    with pytest.raises(AppError, match="seed not supported by the OpenAI provider"):
        strategy.generate("prompt", seed=1)
    strategy.session.post.assert_not_called()


def test_flux_enforces_its_reference_limit():
    strategy = create_image_generator(_config(IMAGE_GENERATION_PROVIDER="flux"))
    strategy.session = Mock()
    references = [Image.new("RGB", (2, 2))] * (MAX_REFERENCES + 1)
    with pytest.raises(AppError, match=f"at most {MAX_REFERENCES} reference images"):
        strategy.generate("prompt", references)
    strategy.session.post.assert_not_called()
