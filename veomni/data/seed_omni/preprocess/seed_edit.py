"""Multi-turn image-edit chains."""

from __future__ import annotations

from ....models.seed_omni.utils.conversation import _IMG_TAG_KEY
from .registry import SEED_OMNI_PREPROCESSOR_REGISTRY


@SEED_OMNI_PREPROCESSOR_REGISTRY.register("seed_edit_p23_multi_turn")
def seed_edit_p23_multi_turn_preprocess(conversations, example, **kwargs):
    """Preprocess the ``seed_edit_p23_multi_turn`` multi-turn image-edit chain.

    Input is ShareGPT-style: ``conversations=[{"from": "human"|"gpt",
    "value": "<image>..."}]`` with a per-sample ``images`` list whose bytes are
    ordered by ``<image>`` appearance. Every sample is one human source image
    followed by one or more gpt target images — the ``<image>`` ``from``-sequence
    is always ``(human, gpt, gpt, ..., gpt)`` with 2–7 images per sample, exactly
    one ``<image>`` per message value, and ``len(images)`` == ``<image>`` token
    count (verified across all 21377 rows).

    The chain ``[human:<image>instr1, gpt:<image>, human:instr2, gpt:<image>,
    ...]`` flattens to ``[source0, instr1, target1, source1, instr2, target2,
    ...]`` where ``source0`` is the human source image and each ``source_{i+1}``
    is a copy of ``target_i`` (the next edit operates on the previous result).
    Source and target are emitted as separate image items so the model can route
    them by ``_img_tag`` — source = clean VAE context + SigLIP, target = noised
    VAE target:

    - human ``<image>`` → ``role=user``, ``_img_tag="edit"`` (a source).
    - gpt ``<image>`` → ``role=assistant``, ``_img_tag="gen"`` (a target); if it
      is not the last ``<image>`` overall, a same-image copy with
      ``role=assistant``, ``_img_tag="edit"`` follows it as the next source.

    Instruction text is emitted as a 2-tuple (no ``_img_tag``) with the turn's
    role.

    Returns ``(constructed, {"image": image_refs})``. ``image_refs`` is a NEW
    list (``example["images"]`` is never mutated) whose length equals the
    flattened image entry count: each primary image appends
    ``example["images"][img_seq]`` (``img_seq`` counts primary ``<image>`` tokens
    only — copies append the same ref again without advancing it). This lets
    ``_build_conversation_list`` pair images by pure sequential order; repeated
    refs still decode once because ``fetch_images`` caches duplicate refs and
    returns independent tensor clones on reuse.
    """
    del kwargs
    role_mapping = {"human": "user", "gpt": "assistant"}
    total = sum(message["value"].count("<image>") for message in conversations)
    sample_images = example.get("images", []) or []

    constructed_conversation = []
    image_refs: list = []
    img_seq = 0
    for message in conversations:
        role = role_mapping[message["from"]]
        value = message["value"]
        n_img = value.count("<image>")
        if n_img > 0:
            for _ in range(n_img):
                if role == "user":
                    constructed_conversation.append([role, ("image", None, {_IMG_TAG_KEY: "edit"})])
                    image_refs.append(sample_images[img_seq])
                else:  # assistant target
                    constructed_conversation.append([role, ("image", None, {_IMG_TAG_KEY: "gen"})])
                    image_refs.append(sample_images[img_seq])
                    if img_seq < total - 1:
                        # Next turn's source is a copy of this target's image —
                        # append the same ref again so the expanded ref list
                        # matches the duplicated layout (decoded twice
                        # downstream). The copy does not advance ``img_seq``.
                        constructed_conversation.append([role, ("image", None, {_IMG_TAG_KEY: "edit"})])
                        image_refs.append(sample_images[img_seq])
                img_seq += 1
            stripped = value.replace("<image>", "").strip()
            if stripped:
                constructed_conversation.append([role, ("text", stripped)])
        else:
            text = value.strip()
            if text:
                constructed_conversation.append([role, ("text", text)])
    return constructed_conversation, {"image": image_refs}
