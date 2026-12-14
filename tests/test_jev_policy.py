"""JeV decision scorer: the image preprocessing that the paper used."""
from PIL import Image
from transformers import AutoImageProcessor

from geojev.jev_policy import JEV_PREPROCESSOR_CONFIG


def _image_processor():
    return AutoImageProcessor.from_pretrained(JEV_PREPROCESSOR_CONFIG)


def test_builtin_preprocessing_has_the_settings_of_the_paper():
    ip = _image_processor()
    assert (ip.patch_size, ip.temporal_patch_size, ip.merge_size) == (16, 2, 2)
    assert tuple(ip.image_mean) == (0.5, 0.5, 0.5) and tuple(ip.image_std) == (0.5, 0.5, 0.5)
    assert ip.size == {"shortest_edge": 65536, "longest_edge": 16777216}


def test_builtin_preprocessing_resizes_to_a_multiple_of_32_pixels():
    # 16 px patches merged 2 x 2: every side is rounded to a multiple of 32 px
    # (700 -> 704, 1000 -> 992), i.e. 44 and 62 patches
    out = _image_processor()(images=[Image.new("RGB", (1000, 700))], return_tensors="pt")
    assert out["image_grid_thw"][0].tolist() == [1, 44, 62]


TESTS = [
    test_builtin_preprocessing_has_the_settings_of_the_paper,
    test_builtin_preprocessing_resizes_to_a_multiple_of_32_pixels,
]
