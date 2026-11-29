import asyncio
import threading
import time
import unittest
from io import BytesIO
from unittest.mock import patch

import cv2
import numpy as np
from starlette.datastructures import Headers, UploadFile

import main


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
        ) -> tuple[tuple[str, ...], list[object]]:
            inference_started.set()
            time.sleep(0.5)
            inference_finished.set()
            return main.DETECTION_CLASSES, []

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


if __name__ == "__main__":
    unittest.main()
