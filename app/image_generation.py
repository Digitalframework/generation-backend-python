"""Image generation behind one strategy interface.

Every provider is an `ImageGenerationStrategy`. The base class owns everything
the providers have in common - the call signature, the "is it configured"
check, the reference-count limit, rejecting options a provider cannot honour,
decoding the returned bytes and the error types - and each concrete strategy
implements only `_generate()`, the provider-specific request:

    OpenAIImageStrategy  app/openai_image.py   OpenAI image edits
    FluxImageStrategy    app/flux.py           Black Forest Labs FLUX.2 API

The strategy is chosen once per process by `create_image_generator(config)`
from IMAGE_GENERATION_PROVIDER, and callers only ever talk to the interface.
"""

import io
from abc import ABC, abstractmethod

import requests
from PIL import Image

from .errors import AppError, UpstreamError


# --------------------------------------------------------------------------- #
# errors shared by every provider
# --------------------------------------------------------------------------- #
class ModelUnavailable(AppError):
    """Generation was asked for but the provider is not configured or refused the key."""

    status = 503
    code = "model_unavailable"


class ContentModerated(AppError):
    """The prompt or a reference image was refused by the provider's filter."""

    status = 422
    code = "content_moderated"


class GenerationTimeout(AppError):
    status = 504
    code = "generation_timeout"


# --------------------------------------------------------------------------- #
# the strategy interface
# --------------------------------------------------------------------------- #
class ImageGenerationStrategy(ABC):
    """One image generation provider.

    Subclasses set the class attributes below and implement `configured` and
    `_generate()`. `generate()` is the only method callers use.
    """

    #: IMAGE_GENERATION_PROVIDER value that selects this strategy.
    name = None
    #: Human-readable provider name for error messages.
    label = None
    #: Most reference images one request may carry; None for no limit here.
    max_references = None
    #: Optional `generate()` arguments this provider can honour.
    supported_options = frozenset()
    #: Shown when generation is requested but `configured` is False.
    unconfigured_message = "Image generation is not configured."

    def __init__(self, config):
        self.config = config
        self.session = requests.Session()

    @property
    @abstractmethod
    def configured(self):
        """True when the provider has the credentials it needs."""

    def generate(
        self,
        prompt,
        references=(),
        seed=None,
        aspect_ratio=None,
        output_format=None,
        safety_tolerance=None,
    ):
        """Generate one image from `prompt` and ordered reference images."""
        if not self.configured:
            raise ModelUnavailable(self.unconfigured_message)
        if self.max_references is not None and len(references) > self.max_references:
            raise AppError(
                f"at most {self.max_references} reference images via the {self.label} API, "
                f"got {len(references)}",
                status=400,
                code="bad_request",
            )
        options = {"seed": seed, "safety_tolerance": safety_tolerance}
        unsupported = [key for key, value in options.items()
                       if value is not None and key not in self.supported_options]
        if unsupported:
            raise AppError(
                f"{' and '.join(unsupported)} not supported by the {self.label} provider.",
                status=400,
                code="bad_request",
            )

        return self._generate(
            prompt,
            references,
            seed=seed,
            aspect_ratio=aspect_ratio,
            output_format=output_format,
            safety_tolerance=safety_tolerance,
        )

    @abstractmethod
    def _generate(self, prompt, references, *, seed, aspect_ratio, output_format,
                  safety_tolerance):
        """Provider-specific request. Arguments are already validated."""

    def _decode(self, raw):
        """Bytes from the provider as a loaded PIL image."""
        try:
            image = Image.open(io.BytesIO(raw))
            image.load()
        except Exception as exc:  # noqa: BLE001 - whatever it is, it is not an image
            raise UpstreamError(f"{self.label} returned an unreadable image: {exc}") from exc
        return image


# --------------------------------------------------------------------------- #
# selection
# --------------------------------------------------------------------------- #
def available_strategies():
    """`{provider name: strategy class}`.

    Imported here rather than at module level because the strategy modules
    import this one for the base class and errors.
    """
    from .flux import FluxImageStrategy
    from .openai_image import OpenAIImageStrategy

    return {s.name: s for s in (OpenAIImageStrategy, FluxImageStrategy)}


def create_image_generator(config):
    strategies = available_strategies()
    provider = config.IMAGE_GENERATION_PROVIDER
    if provider not in strategies:
        raise ValueError(
            "IMAGE_GENERATION_PROVIDER must be one of: " + ", ".join(sorted(strategies))
        )
    return strategies[provider](config)
