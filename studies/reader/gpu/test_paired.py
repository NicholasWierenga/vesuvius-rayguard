"""Portable synthetic-only checks. No GPU, readers, weights, or real stacks needed."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import paired_reader as pair


class RunnerQA(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.inputs = root / "stacks"
        self.maps = root / "maps"
        self.notes = root / "receipts"
        for d in (self.inputs, self.maps, self.notes):
            d.mkdir()

    def synthetic(self, arm="bicubic", shape=(28, 385, 600), dtype=np.uint8):
        file = self.inputs / f"demo-{arm}.npy"
        data = np.lib.format.open_memmap(file, mode="w+", dtype=dtype, shape=shape)
        for i, layer in enumerate(data):
            layer.fill(i)
        del data
        return file

    def test_windows_cover_every_row(self):
        for length in (384, 385, 575, 576, 577, 821, 1408, 1536, 4173, 6328):
            starts = pair.starts(length)
            expected = sorted(set(range(0, length - 383, 192)) | {length - 384})
            self.assertEqual(starts, expected)
            self.assertEqual(len(starts), len(set(starts)))
            coverage = np.zeros(length, dtype=np.float64)
            for i in starts:
                coverage[i : i + 384] += np.maximum(np.hanning(384), 0.001)
            self.assertGreater(coverage.min(), 0)
        self.assertEqual(pair.layout(1408, 1920)["positions_per_view"], 63)
        self.assertEqual(pair.layout(1408, 1920)["last_batch"], 3)
        self.assertEqual(pair.layout(1536, 1920)["positions_per_view"], 63)
        self.assertEqual(pair.layout(768, 768)["positions_per_view"], 9)
        with self.assertRaises(ValueError):
            pair.layout(383, 2048)

    def test_reference_invariants(self):
        source = self.synthetic()
        a = pair.stack(source)
        self.addCleanup(a._mmap.close)
        self.assertFalse(a.flags.writeable)
        dummy = object()
        fake = Mock()
        fake.starts.side_effect = lambda length, tile: sorted(
            set(range(0, length - tile + 1, tile // 2)) | {length - tile}
        )
        fake.predict.return_value = dummy
        self.assertIs(pair.evaluate(fake, "net", a), dummy)
        args, kwargs = fake.predict.call_args
        self.assertIs(args[1], a)
        self.assertEqual(
            kwargs,
            {
                "size": 384,
                "offset": 0,
                "batch": 4,
                "mirror": True,
                "views": (0, 1, 2, 3),
            },
        )
        np.testing.assert_array_equal(args[1][6:23, 0, 0], np.arange(6, 23))
        fake.starts.return_value = [0]
        fake.starts.side_effect = None
        with self.assertRaises(ValueError):
            pair.evaluate(fake, "net", a)

    def test_validation(self):
        self.synthetic()
        self.synthetic("guard", (28, 386, 600))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            pair.plan(self.inputs, ["demo"], ["bicubic", "guard"])
        for layout, dtype in [
            ((27, 384, 384), np.uint8),
            ((28, 384, 384), np.uint16),
            ((28, 384, 380), np.uint8),
        ]:
            self.synthetic("guard", layout, dtype)
            with self.assertRaises(ValueError):
                pair.plan(self.inputs, ["demo"], ["guard"])
        with self.assertRaises(ValueError):
            pair.plan(self.inputs, ["../x"], ["guard"])
        with self.assertRaises(ValueError):
            pair.plan(self.inputs, ["demo"], ["bicubic", "bicubic"])

    def test_resume_and_incremental_ingest(self):
        file = self.synthetic()
        tasks = pair.plan(self.inputs, ["demo"], ["bicubic", "guard"], available=True)
        self.assertEqual(len(tasks), 1)
        job = tasks[0]
        receipt = pair.public_record(job)
        self.assertNotIn("path", receipt)
        self.assertEqual(receipt["output"], "demo-bicubic.npy")
        receipt["input_sha256"] = pair.digest(file)
        receipt["recipe"] = pair.recipe()
        target = self.maps / receipt["output"]
        fake_view = np.zeros((4, 385, 600), dtype=np.float32)
        fake_view[2, 0, 0] = 1
        receipt["output_sha256"] = pair.write_views(target, fake_view, (385, 600))
        np.testing.assert_array_equal(np.load(target), fake_view)
        pair.atomic_json(self.notes / (target.stem + ".json"), receipt)
        self.assertEqual(pair.pending_jobs(tasks, self.maps, self.notes, True), [])
        with self.assertRaises(FileExistsError):
            pair.pending_jobs(tasks, self.maps, self.notes, False)
        self.synthetic("guard")
        new = pair.plan(self.inputs, ["demo"], ["guard"])
        self.assertEqual(len(pair.pending_jobs(new, self.maps, self.notes, True)), 1)
        self.synthetic("guard", (28, 389, 600))
        changed = pair.plan(self.inputs, ["demo"], ["guard"])
        with self.assertRaises(ValueError):
            pair.pending_jobs(changed, self.maps, self.notes, True)
        with file.open("r+b") as f:
            f.seek(-1, 2)
            f.write(bytes([99]))
        with self.assertRaisesRegex(ValueError, "changed"):
            pair.pending_jobs(tasks, self.maps, self.notes, True)

    def test_reject_bad_outputs(self):
        for case in (np.nan, np.inf, -1e-5, 1.1):
            x = np.zeros((4, 10, 11), dtype=np.float32)
            x[2, 1, 1] = case
            with self.assertRaises(ValueError):
                pair.write_views(self.maps / "bad.npy", x, (10, 11))
            self.assertFalse((self.maps / "bad.npy").exists())

    def test_synthetic_end_to_end(self):
        # Identical inputs deliberately still trigger two independent forwards.
        for arm in ("bicubic", "guard"):
            self.synthetic(arm)
        tasks = pair.plan(self.inputs, ["demo"], ["bicubic", "guard"])
        args = SimpleNamespace(
            stacks=self.inputs,
            output=self.maps,
            reports=self.notes,
            reader_root=None,
            weights=None,
            resume=False,
        )
        runtime = Mock()
        runtime.__version__ = "fake"
        runtime.version.cuda = "fake"
        runtime.backends.cudnn.version.return_value = 0
        runtime.cuda.get_device_name.return_value = "synthetic"
        runtime.cuda.max_memory_allocated.return_value = 100
        runtime.cuda.max_memory_reserved.return_value = 140
        state = []

        def capture(model, inputs, **options):
            state.append((inputs.shape, options))
            return np.zeros((4, *inputs.shape[-2:]), dtype=np.float32)

        reader = SimpleNamespace(
            starts=lambda length, tile: pair.starts(length), predict=capture
        )
        with patch.object(
            pair, "load_runtime", return_value=(runtime, reader, "test")
        ) as loader:
            pair.run(args, tasks)
            self.assertEqual(len(state), 2)
            self.assertEqual(runtime.cuda.synchronize.call_count, 4)
            args.resume = True
            pair.run(args, tasks)
            self.assertEqual(loader.call_count, 1)
            self.assertEqual(len(state), 2)
        for i, name in enumerate(("bicubic", "guard")):
            path = self.maps / f"demo-{name}.npy"
            record = json.loads((self.notes / (path.stem + ".json")).read_text())
            self.assertEqual(record["output_sha256"], pair.digest(path))
            self.assertEqual(record["cold_first_call"], i == 0)
            self.assertFalse(record["recipe"]["reuse"])
            self.assertEqual(record["recipe"]["forward_layers_half_open"], [6, 23])

    def test_watcher(self):
        source = self.synthetic("guard")
        incomplete = source.with_suffix(".tmp.npy")
        source.replace(incomplete)
        self.synthetic("bicubic")
        geometry = self.inputs / "cases.json"
        geometry.write_text(json.dumps({"demo": {"box": [0, 0, 600, 385]}}))
        args = SimpleNamespace(
            stacks=self.inputs,
            output=self.maps,
            reports=self.notes,
            reader_root=None,
            weights=None,
            resume=False,
            run=True,
            boxes=geometry,
            poll_seconds=1,
            idle_seconds=30,
            stop_file=None,
            case=["demo"],
            arms=["guard", "bicubic"],
        )
        ids = []
        token = object()

        def stage(opts, jobs, runtime=None):
            ids.append((jobs[0]["output"], runtime))
            return token

        def finish(seconds):
            incomplete.replace(source)

        with (
            patch.object(pair, "run", side_effect=stage),
            patch.object(pair.time, "sleep", side_effect=finish),
        ):
            self.assertEqual(pair.watch(args), set())
        self.assertEqual(ids, [("demo-bicubic.npy", None), ("demo-guard.npy", token)])
        geometry.write_text(json.dumps({"demo": {"box": [0, 0, 600, 386]}}))
        with self.assertRaisesRegex(ValueError, "declared"):
            pair.watch(args)

    def test_no_gpu_runtime(self):
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("infer", sys.modules)
        self.assertNotIn("reader", sys.modules)
        with self.assertRaises(ValueError):
            (self.inputs / "reader.py").write_text("raise AssertionError()")
            pair.validated_source(self.inputs)


if __name__ == "__main__":
    unittest.main()
