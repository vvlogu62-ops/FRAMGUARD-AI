import asyncio
import threading
import time
import unittest
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from starlette.datastructures import Headers, UploadFile

import main


class FakeOnnxSession:
    def __init__(self, predictions: np.ndarray) -> None:
        self.predictions = predictions
        self.inputs: dict[str, np.ndarray] | None = None

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="images")]

    def run(
        self,
        output_names: None,
        inputs: dict[str, np.ndarray],
    ) -> list[np.ndarray]:
        assert output_names is None
        self.inputs = inputs
        return [self.predictions[None]]


class InferenceConcurrencyTests(unittest.IsolatedAsyncioTestCase):
    async def test_health_remains_responsive_during_inference(self) -> None:
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        encoded, image_bytes = cv2.imencode(".png", image)
        self.assertTrue(encoded)
        upload = UploadFile(
            file=BytesIO(image_bytes.tobytes()),
            filename="smoke.png",
            headers=Headers({"content-type": "image/png"}),
        )
        inference_started = threading.Event()
        inference_finished = threading.Event()

        def slow_inference(
            frame: np.ndarray,
            mode: str,
        ) -> list[tuple[str, float, float, float, float, float]]:
            self.assertEqual(frame.shape, image.shape)
            self.assertEqual(mode, "all")
            inference_started.set()
            time.sleep(0.5)
            inference_finished.set()
            return []

        with patch.object(main, "run_inference", side_effect=slow_inference):
            detection_task = asyncio.create_task(
                main.detect(file=upload, mode="all")
            )
            await asyncio.wait_for(
                asyncio.to_thread(inference_started.wait),
                timeout=1,
            )

            started = time.perf_counter()
            health_response = main.health()
            health_duration = time.perf_counter() - started

            self.assertFalse(inference_finished.is_set())
            self.assertLess(health_duration, 0.1)
            self.assertEqual(health_response["status"], "online")
            self.assertEqual((await detection_task)["detections"], [])


class OnnxInferenceTests(unittest.TestCase):
    def test_preprocess_letterboxes_to_model_size(self) -> None:
        frame = np.zeros((80, 40, 3), dtype=np.uint8)

        model_input, scale, pad_x, pad_y = main.prepare_model_input(frame)

        self.assertEqual(model_input.shape, (1, 3, 320, 320))
        self.assertEqual((scale, pad_x, pad_y), (4, 80, 0))
        np.testing.assert_allclose(model_input[0, :, 0, 0], 114 / 255)
        np.testing.assert_array_equal(model_input[0, :, 100, 100], 0)

    def test_run_inference_filters_deer_mode_and_unscales_boxes(self) -> None:
        predictions = np.array(
            [
                [10, 20, 30, 40, 0.9, 0],
                [20, 10, 40, 30, 0.8, main.DETECTION_CLASSES.index("deer")],
                [5, 5, 10, 10, 0.7, main.DETECTION_CLASSES.index("goat")],
                [6, 6, 11, 11, 0.75, main.DETECTION_CLASSES.index("domestic goat")],
                [0, 0, 0, 0, 0, 0],
            ],
            dtype=np.float32,
        )
        session = FakeOnnxSession(predictions)
        frame = np.zeros((32, 32, 3), dtype=np.uint8)

        with patch.object(main, "get_onnx_session", return_value=session):
            all_detections = main.run_inference(frame, "all")
            deer_detections = main.run_inference(frame, "deer")

        self.assertEqual(
            [detection[0] for detection in all_detections],
            ["person", "deer", "goat", "goat"],
        )
        self.assertEqual([detection[0] for detection in deer_detections], ["deer"])
        self.assertEqual(deer_detections[0][2:], (2.0, 1.0, 4.0, 3.0))
        self.assertIsNotNone(session.inputs)
        self.assertEqual(session.inputs["images"].shape, (1, 3, 320, 320))

    def test_detect_merges_overlapping_goat_prompt_aliases(self) -> None:
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        encoded, image_bytes = cv2.imencode(".png", image)
        self.assertTrue(encoded)
        upload = UploadFile(
            file=BytesIO(image_bytes.tobytes()),
            filename="goat.png",
            headers=Headers({"content-type": "image/png"}),
        )
        goat_detections = [
            ("goat", 0.7, 2.0, 2.0, 20.0, 20.0),
            ("goat", 0.85, 3.0, 3.0, 21.0, 21.0),
        ]

        with patch.object(main, "run_inference", return_value=goat_detections):
            result = asyncio.run(main.detect(file=upload, mode="all"))

        self.assertEqual(len(result["detections"]), 1)
        self.assertEqual(result["detections"][0]["class_name"], "goat")
        self.assertEqual(result["detections"][0]["confidence"], 0.85)


if __name__ == "__main__":
    unittest.main()
