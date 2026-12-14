from io import BytesIO

import numpy as np
from ctjepa.data.stage4 import encode_record, read_record_from


def test_stage4_record_round_trip() -> None:
    image = np.arange(5 * 7 * 9, dtype=np.int16).reshape(5, 7, 9) - 1024
    body = (image > -900).astype(np.uint8)
    payload = encode_record(image, body, {"sample_id": "test__1"})
    decoded_image, decoded_body, metadata = read_record_from(
        BytesIO(payload), expected_length=len(payload)
    )
    np.testing.assert_array_equal(decoded_image, image)
    np.testing.assert_array_equal(decoded_body, body)
    assert metadata["sample_id"] == "test__1"
