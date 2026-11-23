"""OpenAI image generation strategy (the `openai` provider).

Uses the image edits endpoint so the room composite and product photos go in
as ordered reference images. The result comes back inline as base64.
"""

import base64

import requests

from .errors import AppError, UpstreamError
from .image_generation import (
    ContentModerated,
    GenerationTimeout,
    ImageGenerationStrategy,
    ModelUnavailable,
)
from .storage import png_bytes

EDITS_URL = "https://api.openai.com/v1/images/edits"


class OpenAIImageStrategy(ImageGenerationStrategy):
    name = "openai"
    label = "OpenAI"
    unconfigured_message = "Set OPENAI_API_KEY to enable OpenAI image generation."

    @property
    def configured(self):
        return bool(self.config.OPENAI_API_KEY)

    def _generate(self, prompt, references, *, seed, aspect_ratio, output_format,
                  safety_tolerance):
        data = {"model": self.config.OPENAI_IMAGE_MODEL, "prompt": prompt,
                "output_format": output_format or "png"}
        if aspect_ratio:
            data["size"] = _size_for(aspect_ratio)
        files = [("image[]", (f"image-{index}.png", png_bytes(image), "image/png"))
                 for index, image in enumerate(references, 1)]

        try:
            response = self.session.post(
                EDITS_URL, data=data, files=files,
                headers={"Authorization": f"Bearer {self.config.OPENAI_API_KEY}"},
                timeout=(15, self.config.OPENAI_IMAGE_TIMEOUT))
        except requests.Timeout as exc:
            raise GenerationTimeout("OpenAI image editing timed out.") from exc
        except requests.RequestException as exc:
            raise UpstreamError("Could not reach OpenAI image editing.") from exc

        if response.status_code == 401:
            raise ModelUnavailable("OpenAI rejected the backend credential (HTTP 401).")
        if response.status_code == 403:
            raise ModelUnavailable(f"OpenAI denied image-edit access for {data['model']} (HTTP 403).")
        try:
            body = response.json()
        except ValueError as exc:
            raise UpstreamError(f"Invalid OpenAI response (HTTP {response.status_code}).") from exc
        if not response.ok:
            error = body.get("error") or {}
            if error.get("code") in ("moderation_blocked", "content_policy_violation"):
                raise ContentModerated("OpenAI declined the prompt or a reference image.")
            raise UpstreamError(f"OpenAI image editing failed (HTTP {response.status_code}).",
                                details=error.get("message"))

        try:
            raw = base64.b64decode(body["data"][0]["b64_json"], validate=True)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise UpstreamError("OpenAI returned an unreadable image.") from exc
        return self._decode(raw)


def _size_for(aspect_ratio):
    """`W:H` as an OpenAI size string, long edge 1536, on the API's 16-pixel grid."""
    w, h = map(int, aspect_ratio.split(":"))
    if min(w, h) <= 0 or max(w, h) > 3 * min(w, h):
        raise AppError("OpenAI requires an aspect ratio between 1:3 and 3:1.",
                       status=400, code="bad_request")
    # Preserve the room framing on the API's 16-pixel size grid.
    scale = 1536 / max(w, h)
    return f"{round(w * scale / 16) * 16}x{round(h * scale / 16) * 16}"
