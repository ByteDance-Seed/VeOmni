from io import BytesIO

import numpy as np
import PIL.Image
import pytest

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data.multimodal.image_utils import load_image


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def _make_image(mode: str = "RGB") -> "PIL.Image.Image":
    return PIL.Image.new(mode, (8, 8), color=(255, 0, 0))


def _encode_image(image: "PIL.Image.Image", fmt: str = "PNG") -> bytes:
    buffer = BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def test_load_image_preserves_requested_alpha(tmp_path):
    image = PIL.Image.new("RGBA", (3, 5), (10, 20, 30, 47))
    path = tmp_path / "alpha.png"
    payload = _encode_image(image)
    path.write_bytes(payload)
    for source in (str(path), payload, image, {"path": str(path)}, {"bytes": payload}, {"image": image}):
        assert load_image(source, mode="RGBA").tobytes() == image.tobytes()
        assert load_image(source).mode == "RGB"


def test_load_image_from_path(tmp_path):
    image_path = tmp_path / "image.jpg"
    _make_image().save(image_path)

    image = load_image(str(image_path))

    assert isinstance(image, PIL.Image.Image)
    assert image.mode == "RGB"


@pytest.mark.parametrize("payload_type", [bytes, bytearray], ids=["bytes", "bytearray"])
def test_load_image_from_bytes(payload_type):
    image = load_image(payload_type(_encode_image(_make_image())))

    assert isinstance(image, PIL.Image.Image)
    assert image.mode == "RGB"


def test_load_image_from_pil():
    image = load_image(_make_image(mode="RGBA"))

    assert isinstance(image, PIL.Image.Image)
    assert image.mode == "RGB"
    # Alpha is dropped, not composited: a fully transparent red pixel stays red.
    transparent_red = PIL.Image.new("RGBA", (8, 8), (255, 0, 0, 0))
    assert np.array(load_image(transparent_red))[0, 0].tolist() == [255, 0, 0]


def test_load_image_from_pil_converts_grayscale_to_rgb():
    image = load_image(PIL.Image.new("L", (8, 8), color=128))

    assert isinstance(image, PIL.Image.Image)
    assert image.mode == "RGB"
    assert np.array(image).shape == (8, 8, 3)


def test_load_image_from_dict_with_path(tmp_path):
    image_path = tmp_path / "image.jpg"
    _make_image().save(image_path)

    image = load_image({"path": str(image_path), "bytes": None})

    assert isinstance(image, PIL.Image.Image)
    assert image.mode == "RGB"


def test_load_image_from_dict_with_bytes():
    image = load_image({"path": None, "bytes": _encode_image(_make_image())})

    assert isinstance(image, PIL.Image.Image)
    assert image.mode == "RGB"


def test_load_image_from_dict_falls_back_to_bytes_when_path_missing():
    # `datasets` stores only a basename in "path" for embedded images.
    image = load_image({"path": "sample.png", "bytes": _encode_image(_make_image())})

    assert isinstance(image, PIL.Image.Image)
    assert image.mode == "RGB"


def test_load_image_from_dict_with_missing_path_and_no_bytes():
    with pytest.raises(FileNotFoundError):
        load_image({"path": "missing.png", "bytes": None})


def test_load_image_from_dict_with_embedded_pil():
    image = load_image({"image": _make_image(mode="RGBA")})

    assert isinstance(image, PIL.Image.Image)
    assert image.mode == "RGB"


def test_load_image_from_unsupported_dict():
    with pytest.raises(ValueError, match="Unsupported image dict"):
        load_image({"url": "http://example.com/image.jpg"})


def test_load_image_unsupported_type():
    with pytest.raises(NotImplementedError, match="Unsupported image type"):
        load_image(1)


def test_load_image_ndarray_not_implemented():
    # np.ndarray is in the ImageInput union but has no branch yet; pin the behavior.
    with pytest.raises(NotImplementedError, match="Unsupported image type"):
        load_image(np.zeros((8, 8, 3), dtype=np.uint8))
