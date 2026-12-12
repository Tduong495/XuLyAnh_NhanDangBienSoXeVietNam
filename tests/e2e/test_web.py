"""Kiểm thử trình duyệt với FastAPI chạy cục bộ."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
from playwright.sync_api import expect, sync_playwright


BASE_URL = os.environ.get("ALPR_TEST_URL", "http://127.0.0.1:8000")
SAMPLE = Path(__file__).resolve().parents[2] / "data" / "images" / "anh_gia_lap.png"


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        playwright = cls.enterClassContext(sync_playwright())
        cls.browser = playwright.chromium.launch(executable_path=os.environ.get("ALPR_TEST_CHROMIUM"))
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.page = self.browser.new_page(accept_downloads=True)
        self.addCleanup(self.page.close)
        self.page.goto(BASE_URL)

    def test_upload_image_shows_plate_and_annotation(self):
        self.page.locator("#file").set_input_files(SAMPLE)
        self.page.get_by_role("button", name="Nhận dạng").click()
        expect(self.page.get_by_text("30F12345", exact=True)).to_be_visible()
        image = self.page.locator("#annotated")
        expect(image).to_be_visible()
        self.page.wait_for_function("document.querySelector('#annotated').naturalWidth > 0")

    def test_invalid_image_shows_error(self):
        self.page.locator("#file").set_input_files({
            "name": "invalid.png", "mimeType": "image/png", "buffer": b"invalid image",
        })
        self.page.get_by_role("button", name="Nhận dạng").click()
        expect(self.page.get_by_role("status")).to_have_text("Khong doc duoc anh.")
        expect(self.page.locator("#results")).to_be_hidden()

    def test_upload_video_downloads_annotations(self):
        with TemporaryDirectory() as directory:
            video = Path(directory) / "sample.avi"
            frame = cv2.imread(str(SAMPLE))
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (w, h))
            try:
                self.assertTrue(writer.isOpened())
                for _ in range(3):
                    writer.write(frame)
            finally:
                writer.release()
            self.page.locator("#source").select_option("video")
            self.page.locator("#file").set_input_files(video)
            self.page.get_by_role("button", name="Nhận dạng").click()
            link = self.page.get_by_role("link", name="Tải video đánh dấu")
            expect(link).to_be_visible()
            with self.page.expect_download() as download:
                link.click()
            self.assertTrue(download.value.path().read_bytes().startswith(b"RIFF"))
