"""Cosmos3-Nano video and action generation as SeedOmni modules.

``cosmos3_text_encoder`` -> ``cosmos3_mot`` <- ``cosmos3_flow_connector`` <- ``cosmos3_vae``:

* ``text_encoder`` — the reasoner tower's word embedding; tokenizes the prompt in
  the DataLoader worker.
* ``vae`` — the frozen Wan2.2 VAE; cuts and resizes the clip in the worker and is
  cacheable (``OfflineEncodingMixin``).
* ``mot`` — every decoder block of both towers. They stay one module because each
  block's two passes share one attention softmax.
* ``flow_connector`` — video projections and loss, shared timestep embedding,
  noise sampling, and denoising schedules.
* ``action`` — optional per-embodiment action projections and loss.

``core/`` is the framework-neutral numeric code, carried over from the DiT port.
"""

from . import action, flow_connector, hf_layout, mot, text_encoder, vae  # noqa: F401
