"""Per-item ConversationItem metadata keys shared across MiniMax-H3 SeedOmni modules."""

from __future__ import annotations


TEXT_ENCODED_KEY = "minimax_h3_text_encoded"
VIDEO_LATENT_KEY = "minimax_h3_video_latent"
AUDIO_LATENT_KEY = "minimax_h3_audio_latent"
IMAGE_LATENT_KEY = "minimax_h3_image_latent"

COND_KIND_KEY = "minimax_h3_cond_kind"
REF_INDEX_KEY = "minimax_h3_ref_index"
KEYFRAME_INDICES_KEY = "minimax_h3_keyframe_indices"

TEXT_TOKEN_TAGS_KEY = "minimax_h3_text_token_tags"
NEG_TEXT_TOKEN_TAGS_KEY = "minimax_h3_neg_text_token_tags"

HAS_AUDIO_KEY = "minimax_h3_has_audio"
NUM_FRAMES_KEY = "minimax_h3_num_frames"
LATENT_GEOMETRY_KEY = "minimax_h3_latent_geometry"
VIDEO_PREPARED_KEY = "minimax_h3_video_prepared"
IMAGE_PREPARED_KEY = "minimax_h3_image_prepared"
AUDIO_PREPARED_KEY = "minimax_h3_audio_prepared"
REF_AUDIO_T_KEY = "minimax_h3_ref_audio_t"
KEYFRAMES_EXTRACTED_KEY = "minimax_h3_keyframes_extracted"
