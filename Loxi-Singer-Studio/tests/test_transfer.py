import hashlib
import io
from pathlib import Path
import tempfile
import unittest
import urllib.request
from unittest.mock import patch

from studio import __version__, models


class Transfers(unittest.TestCase):
    def test_whisper_metadata_identifies_studio_without_overriding_explicit_headers(self):
        url = models.model_urls(models.CATALOG["whisper"]["files"][0], "hf-mirror")[0]
        with patch("urllib.request.HTTPSHandler.https_open") as send:
            send.return_value.code = 200
            models.open_download(url, timeout=1)
            request = send.call_args.args[0]
            self.assertEqual(request.get_header("User-agent"), f"Loxi-Singer-Studio/{__version__}")
            custom = urllib.request.Request(url, headers={"User-Agent": "Custom", "Range": "bytes=0-7"})
            models.open_download(custom, timeout=1)
            self.assertEqual(custom.get_header("User-agent"), "Custom")
            self.assertEqual(custom.get_header("Range"), "bytes=0-7")

    def test_compares_completed_chunks_and_abandons_slow_sources_only_with_an_alternative(self):
        rates = models.Transfer({"size": 30, "name": "file"}, self.fail)
        hosts = ["mirror", "hf"]
        self.assertEqual([rates.choose(hosts, i) for i in range(2)], hosts)
        self.assertFalse(rates.sluggish("mirror", 10, 10))
        rates.observe("hf", 1024, 1)
        rates.observe("mirror", 1024, 5)
        self.assertTrue(rates.sluggish("mirror", 10, 10))
        self.assertFalse(rates.sluggish("hf", 1024, 2))
        self.assertTrue(rates.sluggish("hf", 256, 8))
        self.assertEqual(rates.choose(hosts, 0), "hf")
        self.assertEqual(rates.choose(["mirror"], 1), "mirror")
        self.assertEqual(rates.choose(["hf"], 0), "hf")

    def test_eta_excludes_resumed_bytes(self):
        mb = 1024 * 1024
        reports = []
        with patch.object(models.time, "monotonic", side_effect=[100, 101, 102]):
            transfer = models.Transfer({"size": 100 * mb, "name": "model.pt"}, reports.append)
            transfer.update(80 * mb, None, 80 * mb)
            transfer.update(82 * mb, "https://example.org/path?secret", 2 * mb)
        self.assertNotIn("MiB/s", reports[0])
        self.assertIn("example.org · 1.00 MiB/s · ETA 00:18", reports[-1])
        self.assertNotIn("secret", reports[-1])
        self.assertTrue(reports[-1].endswith(" 82%"))

    def test_alternate_source_preserves_completed_blocks_and_verifies_checksum(self):
        first = b"x" * (8 * 1024 * 1024)
        digest = hashlib.sha256(first + b"ok").hexdigest()
        info = dict(name="x.pt", sha256=digest, size=len(first) + 2,
                    urls=["https://mirror.test/item", "https://hf.test/item"])

        def fetch(req, timeout):
            self.assertEqual(req.get_header("Range"), f"bytes={len(first)}-{len(first)+1}")
            if req.host == "hf.test":
                raise OSError("unavailable")
            response = io.BytesIO(b"ok")
            response.headers = {"Content-Range": f"bytes {len(first)}-{len(first)+1}/{len(first)+2}"}
            return response

        with tempfile.TemporaryDirectory() as tmp, patch.object(models, "open_download", fetch):
            out = Path(tmp) / "output"
            resume = Path(tmp) / (".parts-" + digest)
            resume.mkdir()
            (resume / "0").write_bytes(first)
            def report(_):
                pass
            models.ranged_file(info, out, report, lambda: False, transfer=models.Transfer(info, report))
            self.assertEqual(out.read_bytes(), first + b"ok")
            (resume / "0").write_bytes(b"a" * len(first))
            with self.assertRaises(models.IntegrityError):
                models.ranged_file(info, out, report, lambda: False, transfer=models.Transfer(info, report))
            self.assertFalse(resume.exists())

    def test_assembly_progress_cancel_resume_and_checksum(self):
        data = b"a" * (4 * 1024 * 1024)
        info = dict(name="file", url="https://example.org/f", size=len(data),
                    sha256=hashlib.sha256(data).hexdigest())
        reports = []
        with tempfile.TemporaryDirectory() as tmp, patch.object(models, "open_download") as get:
            out = Path(tmp) / "out"
            parts = out.parent / (".parts-" + info["sha256"])
            parts.mkdir()
            part = parts / "0"
            part.write_bytes(data)
            def run(cancel=False):
                rates = models.Transfer(info, reports.append)
                models.ranged_file(info, out, reports.append,
                                   lambda: cancel and any("MiB" in r for r in reports),
                                   transfer=rates)
            with patch.object(models.time, "monotonic", side_effect=range(20)):
                with self.assertRaises(InterruptedError):
                    run(True)
            self.assertTrue(any("1/4 MiB" in r and "ETA" in r for r in reports))
            self.assertEqual(part.read_bytes(), data)
            self.assertFalse(any(r.endswith("100%") for r in reports))
            run()
            self.assertEqual(out.read_bytes(), data)
            self.assertTrue(reports[-1].endswith("100%"))
            reports.clear()
            part.write_bytes(b"x" * len(data))
            with self.assertRaises(models.IntegrityError):
                run()
            self.assertFalse(any(r.endswith("100%") for r in reports))
            get.assert_not_called()

    def test_cancel_does_not_block_other_downloads(self):
        slots = models.DownloadSlots(1)
        with slots.acquire(lambda: False):
            with self.assertRaises(InterruptedError), slots.acquire(lambda: True):
                self.fail("should be cancelled")
        self.assertFalse(slots.waiting)
        self.assertEqual(slots.free, 1)

    def test_retry_only_requests_missing_bytes_within_a_block(self):
        data = b"prefix-tail"
        info = dict(name="item", sha256=hashlib.sha256(data).hexdigest(), size=len(data),
                    urls=["https://mirror.test/file", "https://hf.test/file"])
        ranges = []

        def fetch(req, timeout):
            ranges.append((req.host, req.get_header("Range")))
            n = 0 if len(ranges) == 1 else 7
            response = io.BytesIO(data[:7] if n == 0 else data[7:])
            response.headers = {"Content-Range": f"bytes {n}-10/11"}
            return response

        with tempfile.TemporaryDirectory() as tmp, patch.object(models, "open_download", fetch):
            out = Path(tmp) / "output"
            progress = []
            models.ranged_file(info, out, progress.append, lambda: False,
                               transfer=models.Transfer(info, progress.append))
            self.assertEqual(out.read_bytes(), data)
            self.assertTrue(progress[-1].endswith(" 100%"))
        self.assertEqual(ranges, [("mirror.test", "bytes=0-10"), ("hf.test", "bytes=7-10")])

    def test_actual_cdn_suppresses_duplicate_sampling_and_implausible_eta(self):
        reports = []
        urls = ["https://hf-mirror.com/m", "https://huggingface.co/m"]
        with patch.object(models.time, "monotonic", side_effect=[10, 11, 12]):
            transfer = models.Transfer({"size": 3 * 1024**3, "name": "vocal"}, reports.append)
            transfer.endpoints = dict.fromkeys(urls, "us.aws.cdn.hf.co")
            transfer.observe(urls[0], 1024, 1)
            transfer.observe(urls[1], 1025, 1)
            self.assertEqual(transfer.choose(urls, 0), urls[1])
            transfer.update(1, urls[0], 1)
            transfer.update(32769, urls[1], 32768)
        self.assertIn("us.aws.cdn.hf.co", reports[0])
        self.assertNotIn("0.00 MiB/s", reports[0])
        self.assertNotIn("ETA", str(reports))

    def test_restart_resumes_partial_and_reports_final_host_without_query(self):
        payload = b"abcdefg"
        info = dict(size=7, name="model", sha256=hashlib.sha256(payload).hexdigest(),
                    url="https://hf-mirror.com/m")
        stopped = False
        def report(detail):
            nonlocal stopped
            if detail.endswith("42%"):
                stopped = True
        def reply(start, data):
            response = io.BytesIO(data)
            response.headers = {"Content-Range": f"bytes {start}-6/7"}
            response.geturl = lambda: "https://us.aws.cdn.hf.co/file?private"
            return response

        with tempfile.TemporaryDirectory() as tmp, patch.object(models, "open_download") as get:
            out = Path(tmp) / "temp"
            get.return_value = reply(0, payload[:3])
            with self.assertRaises(InterruptedError):
                models.ranged_file(info, out, report, lambda: stopped, transfer=models.Transfer(info, report))
            self.assertFalse(out.exists())
            get.return_value = reply(3, payload[3:])
            rates = models.Transfer(info, lambda _: None)
            models.ranged_file(info, out, report, lambda: False, transfer=rates)
            self.assertEqual(get.call_args.args[0].get_header("Range"), "bytes=3-6")
            self.assertEqual(rates.host, "us.aws.cdn.hf.co")
            self.assertEqual(out.read_bytes(), payload)

    def test_insufficient_space_precedes_network(self):
        with patch.object(models, "open_download") as get, tempfile.TemporaryDirectory() as tmp:
            with patch.object(models.shutil, "disk_usage") as disk:
                disk.return_value.free = 1
                with self.assertRaisesRegex(OSError, "可用空间不足"):
                    models.download("svs", tmp)
            get.assert_not_called()
