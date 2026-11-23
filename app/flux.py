"""FLUX.2 generation via the hosted Black Forest Labs API.

Multi-reference works differently here than in the local pipeline: references go
in as numbered fields, `input_image` through `input_image_8`, rather than as one
list. Eight is the API's ceiling (the playground allows ten).

The API is asynchronous. Submitting returns a `polling_url`, which is polled
until the status turns `Ready`, at which point the result carries a signed URL
to the image — valid for ten minutes, so it is downloaded immediately rather
than handed to the caller.

Requests are still serialised behind a lock here only insofar as each call
blocks its own worker; there is no GPU to contend for, so concurrent requests
are fine.

This is the `flux` strategy of app/image_generation.py; the shared interface,
errors and provider selection live there.
"""

import base64
import io
import logging
import time

import requests
from PIL import Image

from .errors import UpstreamError
from .image_generation import (
    ContentModerated,
    GenerationTimeout,
    ImageGenerationStrategy,
    ModelUnavailable,
)

log = logging.getLogger(__name__)

# The API's ceiling. The playground allows ten; this is not that.
MAX_REFERENCES = 8

# Statuses that mean the request is still in flight.
PENDING_STATUSES = {"Pending", "Queued", "Processing", "Request Accepted"}


class FluxImageStrategy(ImageGenerationStrategy):
    """The `flux` provider: submit, poll to completion, download."""

    name = "flux"
    label = "FLUX"
    max_references = MAX_REFERENCES
    supported_options = frozenset({"seed", "safety_tolerance"})
    unconfigured_message = (
        "FLUX_API_KEY is not set, so generation is unavailable. "
        "Get a key from https://dashboard.bfl.ai and put it in .env"
    )

    @property
    def configured(self):
        return bool(self.config.FLUX_API_KEY)

    def _generate(self, prompt, references, *, seed, aspect_ratio, output_format,
                  safety_tolerance):
        payload = {"prompt": prompt}
        # input_image, then input_image_2 .. input_image_8 — the API numbers them
        # rather than taking an array.
        for index, image in enumerate(references):
            field = "input_image" if index == 0 else f"input_image_{index + 1}"
            payload[field] = encode_reference(image, self.config.FLUX_REFERENCE_MAX_EDGE)

        if seed is not None:
            payload["seed"] = seed
        if aspect_ratio:
            payload["aspect_ratio"] = aspect_ratio
        payload["output_format"] = output_format or self.config.FLUX_OUTPUT_FORMAT
        if safety_tolerance is not None:
            payload["safety_tolerance"] = safety_tolerance

        polling_url = self._submit(payload)
        sample_url = self._poll(polling_url)
        return self._download(sample_url)

    # -- internals -------------------------------------------------------

    def _headers(self):
        return {"x-key": self.config.FLUX_API_KEY, "Accept": "application/json"}

    def _submit(self, payload):
        try:
            resp = self.session.post(
                self.config.FLUX_API_URL,
                headers=self._headers(),
                json=payload,
                timeout=self.config.FLUX_SUBMIT_TIMEOUT,
            )
        except requests.RequestException as exc:
            raise UpstreamError(f"Could not reach the FLUX API: {exc}") from exc

        if resp.status_code in (401, 403):
            raise ModelUnavailable("The FLUX API rejected FLUX_API_KEY")
        if resp.status_code == 402:
            raise UpstreamError("The FLUX account is out of credit")
        if resp.status_code == 422:
            raise ContentModerated(_message(resp) or "The request was refused by the API")
        if resp.status_code == 429:
            raise UpstreamError("Rate limited by the FLUX API; retry shortly")
        if not resp.ok:
            raise UpstreamError(
                f"FLUX API returned {resp.status_code}", details=_message(resp)
            )

        body = _json(resp)
        polling_url = body.get("polling_url")
        if not polling_url:
            raise UpstreamError(f"FLUX API gave no polling_url: {body}")
        log.info("flux request %s submitted", body.get("id"))
        return polling_url

    def _poll(self, polling_url):
        started = time.monotonic()
        deadline = started + self.config.FLUX_TIMEOUT
        interval = self.config.FLUX_POLL_INTERVAL
        polls, last_status = 0, None

        while True:
            if time.monotonic() > deadline:
                raise GenerationTimeout(
                    f"FLUX did not finish within {self.config.FLUX_TIMEOUT}s"
                )
            try:
                resp = self.session.get(
                    polling_url, headers=self._headers(), timeout=self.config.FLUX_SUBMIT_TIMEOUT
                )
            except requests.RequestException as exc:
                raise UpstreamError(f"Polling the FLUX API failed: {exc}") from exc

            if not resp.ok:
                raise UpstreamError(
                    f"Polling returned {resp.status_code}", details=_message(resp)
                )

            body = _json(resp)
            status = body.get("status")
            polls += 1
            if status != last_status:
                log.info("flux status %s after %.1fs", status, time.monotonic() - started)
                last_status = status

            if status == "Ready":
                sample = (body.get("result") or {}).get("sample")
                if not sample:
                    raise UpstreamError(f"FLUX reported Ready with no image: {body}")
                log.info("flux ready after %.1fs and %d polls", time.monotonic() - started, polls)
                return sample
            if status in ("Error", "Failed"):
                raise UpstreamError(f"FLUX generation failed: {body.get('result') or body}")
            if status and "Moderated" in status:
                # Covers "Request Moderated" and "Content Moderated".
                raise ContentModerated(f"FLUX refused the request: {status}")
            if status and status not in PENDING_STATUSES:
                log.warning("unrecognised FLUX status %r, still waiting", status)

            time.sleep(interval)

    def _download(self, url):
        """Fetch the result. Its signed URL is only valid for ten minutes."""
        try:
            resp = self.session.get(url, timeout=self.config.FLUX_DOWNLOAD_TIMEOUT)
        except requests.RequestException as exc:
            raise UpstreamError(f"Could not download the generated image: {exc}") from exc
        if not resp.ok:
            raise UpstreamError(f"Downloading the generated image returned {resp.status_code}")
        return self._decode(resp.content)


def encode_reference(image, max_edge):
    """Base64 PNG, bounded in size.

    Every reference is inlined into the request body, so an unresized phone
    photo is megabytes of base64 on the wire for no benefit.
    """
    if image.mode not in ("RGB", "RGBA"):
        image = image.convert("RGB")
    if max(image.size) > max_edge:
        scale = max_edge / max(image.size)
        image = image.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
            Image.LANCZOS,
        )

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _json(resp):
    try:
        return resp.json()
    except ValueError as exc:
        raise UpstreamError("FLUX API returned non-JSON") from exc


def _message(resp):
    try:
        body = resp.json()
    except ValueError:
        return (resp.text or "").strip()[:200] or None
    if isinstance(body, dict):
        detail = body.get("detail") or body.get("message") or body.get("error")
        # FastAPI validation errors arrive as a list of objects.
        if isinstance(detail, list):
            return "; ".join(str(d.get("msg", d)) for d in detail)[:300]
        return detail
    return None
