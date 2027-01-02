"""Tests for scripts/pipeline/s3_utils.py (no AWS calls)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "pipeline"))

from s3_utils import s3_upload_with_verify  # noqa: E402


class TestS3UploadWithVerify:
    def test_uploads_and_verifies_on_success(self, tmp_path):
        test_file = tmp_path / "data.h5"
        test_file.write_bytes(b"fake hdf5 data")

        s3 = MagicMock()
        s3.upload_file.return_value = None
        s3.head_object.return_value = {"ContentLength": 14}

        s3_upload_with_verify(s3, test_file, "my-bucket", "path/to/data.h5")

        s3.upload_file.assert_called_once_with(str(test_file), "my-bucket", "path/to/data.h5")
        s3.head_object.assert_called_once_with(Bucket="my-bucket", Key="path/to/data.h5")

    def test_retries_on_upload_failure(self, tmp_path):
        test_file = tmp_path / "data.h5"
        test_file.write_bytes(b"data")

        s3 = MagicMock()
        # First upload fails, second succeeds
        s3.upload_file.side_effect = [Exception("timeout"), None]
        s3.head_object.return_value = {}

        s3_upload_with_verify(s3, test_file, "b", "k", retries=3, retry_delay_s=0)

        assert s3.upload_file.call_count == 2
        assert s3.head_object.call_count == 1

    def test_retries_on_verify_failure(self, tmp_path):
        test_file = tmp_path / "data.h5"
        test_file.write_bytes(b"data")

        s3 = MagicMock()
        s3.upload_file.return_value = None
        # head_object fails first, succeeds second attempt
        s3.head_object.side_effect = [Exception("not found yet"), {}]

        s3_upload_with_verify(s3, test_file, "b", "k", retries=3, retry_delay_s=0)

        assert s3.upload_file.call_count == 2
        assert s3.head_object.call_count == 2

    def test_raises_after_all_retries_exhausted(self, tmp_path):
        test_file = tmp_path / "data.h5"
        test_file.write_bytes(b"data")

        s3 = MagicMock()
        s3.upload_file.return_value = None
        s3.head_object.side_effect = Exception("S3 unavailable")

        with pytest.raises(RuntimeError, match="failed to confirm"):
            s3_upload_with_verify(s3, test_file, "b", "k", retries=2, retry_delay_s=0)

        assert s3.upload_file.call_count == 2
        assert s3.head_object.call_count == 2

    def test_accepts_path_object_and_string(self, tmp_path):
        test_file = tmp_path / "data.h5"
        test_file.write_bytes(b"data")

        s3 = MagicMock()
        s3.upload_file.return_value = None
        s3.head_object.return_value = {}

        # Path object
        s3_upload_with_verify(s3, test_file, "b", "k")
        # String path
        s3_upload_with_verify(s3, str(test_file), "b", "k")
        assert s3.upload_file.call_count == 2
