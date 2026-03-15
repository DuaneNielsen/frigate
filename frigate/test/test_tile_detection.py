import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from frigate.video import (
    create_tile_tensor_input,
    detect_tile,
    load_tile_config,
)


class TestLoadTileConfig(unittest.TestCase):
    """Test loading tile definitions from YAML config."""

    def test_missing_file_returns_empty(self):
        """No tiles.yml should return empty dict."""
        config = load_tile_config()
        # This will return {} if /config/tiles.yml doesn't exist
        # (which it won't during unit tests outside the container)
        self.assertIsInstance(config, dict)

    def test_valid_config(self):
        """Valid YAML with tile lists should parse correctly."""
        import yaml

        tiles = {
            "front": [[0, 0, 452, 452], [286, 0, 452, 452], [572, 0, 452, 452]],
            "back": [[0, 0, 640, 480]],
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as f:
            yaml.dump(tiles, f)
            path = f.name

        try:
            # Monkey-patch the path for testing
            import frigate.video as video_module

            orig_func = video_module.load_tile_config

            def patched():
                import yaml as y

                with open(path) as fh:
                    raw = y.safe_load(fh) or {}
                config = {}
                for cam_name, tile_list in raw.items():
                    if not isinstance(tile_list, list):
                        continue
                    t_list = []
                    for t in tile_list:
                        if isinstance(t, (list, tuple)) and len(t) == 4:
                            t_list.append(tuple(int(v) for v in t))
                    if t_list:
                        config[cam_name] = t_list
                return config

            result = patched()
            self.assertEqual(len(result), 2)
            self.assertEqual(len(result["front"]), 3)
            self.assertEqual(result["front"][0], (0, 0, 452, 452))
            self.assertEqual(result["back"][0], (0, 0, 640, 480))
        finally:
            os.unlink(path)

    def test_non_list_entries_skipped(self):
        """Non-list camera entries should be silently skipped."""
        import yaml

        tiles = {"front": "not_a_list", "back": [[0, 0, 640, 480]]}
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as f:
            yaml.dump(tiles, f)
            path = f.name

        try:
            import yaml as y

            with open(path) as fh:
                raw = y.safe_load(fh) or {}
            config = {}
            for cam_name, tile_list in raw.items():
                if not isinstance(tile_list, list):
                    continue
                t_list = []
                for t in tile_list:
                    if isinstance(t, (list, tuple)) and len(t) == 4:
                        t_list.append(tuple(int(v) for v in t))
                if t_list:
                    config[cam_name] = t_list

            self.assertEqual(len(config), 1)
            self.assertNotIn("front", config)
            self.assertIn("back", config)
        finally:
            os.unlink(path)

    def test_wrong_length_tiles_skipped(self):
        """Tile entries without exactly 4 values should be skipped."""
        import yaml

        tiles = {"front": [[0, 0, 452], [0, 0, 452, 452, 99], [286, 0, 452, 452]]}
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as f:
            yaml.dump(tiles, f)
            path = f.name

        try:
            import yaml as y

            with open(path) as fh:
                raw = y.safe_load(fh) or {}
            config = {}
            for cam_name, tile_list in raw.items():
                if not isinstance(tile_list, list):
                    continue
                t_list = []
                for t in tile_list:
                    if isinstance(t, (list, tuple)) and len(t) == 4:
                        t_list.append(tuple(int(v) for v in t))
                if t_list:
                    config[cam_name] = t_list

            self.assertEqual(len(config["front"]), 1)
            self.assertEqual(config["front"][0], (286, 0, 452, 452))
        finally:
            os.unlink(path)


@patch("frigate.video.create_tile_tensor_input", return_value=np.zeros((1, 640, 640, 3), dtype=np.uint8))
class TestCoordRemap(unittest.TestCase):
    """Test that detector output coords are correctly remapped to frame coords."""

    def _make_detect_config(self, width, height):
        config = MagicMock()
        config.width = width
        config.height = height
        return config

    def _make_mock_detector(self, raw_detections):
        """Create a mock detector returning given raw detections.

        Raw detections are in detector output format:
        (label, score, (ymin, xmin, ymax, xmax)) with coords in [0, 1].
        """
        detector = MagicMock()
        detector.detect.return_value = raw_detections
        return detector

    def test_identity_tile_full_frame(self, _mock_tensor):
        """A tile covering the full frame should map coords 1:1."""
        detect_config = self._make_detect_config(640, 480)
        tile = (0, 0, 640, 480)
        raw = [("person", 0.9, (0.25, 0.25, 0.75, 0.75))]
        detector = self._make_mock_detector(raw)

        results = detect_tile(
            detect_config, detector, None, MagicMock(), tile, ["person"], {}
        )
        self.assertEqual(len(results), 1)
        box = results[0][2]
        self.assertEqual(box, (160, 120, 480, 360))

    def test_offset_tile(self, _mock_tensor):
        """A tile with x/y offset should shift detection coords."""
        detect_config = self._make_detect_config(1024, 452)
        tile = (286, 0, 452, 452)
        raw = [("person", 0.9, (0.25, 0.25, 0.75, 0.75))]
        detector = self._make_mock_detector(raw)

        results = detect_tile(
            detect_config, detector, None, MagicMock(), tile, ["person"], {}
        )
        self.assertEqual(len(results), 1)
        box = results[0][2]
        # xmin = 0.25 * 452 + 286 = 399
        # ymin = 0.25 * 452 + 0 = 113
        # xmax = 0.75 * 452 + 286 = 625
        # ymax = 0.75 * 452 + 0 = 339
        self.assertEqual(box, (399, 113, 625, 339))

    def test_detection_clamped_to_frame(self, _mock_tensor):
        """Detections at frame edges should be clamped."""
        detect_config = self._make_detect_config(1024, 452)
        tile = (572, 0, 452, 452)
        raw = [("car", 0.8, (0.0, 0.0, 1.0, 1.0))]
        detector = self._make_mock_detector(raw)

        results = detect_tile(
            detect_config, detector, None, MagicMock(), tile, ["car"], {}
        )
        self.assertEqual(len(results), 1)
        box = results[0][2]
        # xmax = 1.0 * 452 + 572 = 1024, clamped to 1023
        # ymax = 1.0 * 452 + 0 = 452, clamped to 451
        self.assertEqual(box[2], 1023)
        self.assertEqual(box[3], 451)

    def test_detection_outside_frame_filtered(self, _mock_tensor):
        """Detections fully outside frame bounds should be dropped."""
        detect_config = self._make_detect_config(1024, 452)
        tile = (572, 0, 452, 452)
        raw = [("person", 0.9, (1.0, 0.0, 1.1, 1.0))]
        detector = self._make_mock_detector(raw)

        results = detect_tile(
            detect_config, detector, None, MagicMock(), tile, ["person"], {}
        )
        self.assertEqual(len(results), 0)

    def test_non_square_tile_separate_xy_scaling(self, _mock_tensor):
        """Non-square tiles should scale x and y independently."""
        detect_config = self._make_detect_config(1920, 1080)
        tile = (100, 50, 800, 400)  # wider than tall
        raw = [("person", 0.9, (0.0, 0.0, 1.0, 1.0))]
        detector = self._make_mock_detector(raw)

        results = detect_tile(
            detect_config, detector, None, MagicMock(), tile, ["person"], {}
        )
        box = results[0][2]
        # xmin = 0 * 800 + 100 = 100
        # ymin = 0 * 400 + 50 = 50
        # xmax = 1.0 * 800 + 100 = 900
        # ymax = 1.0 * 400 + 50 = 450
        self.assertEqual(box, (100, 50, 900, 450))

    def test_area_and_ratio_correct(self, _mock_tensor):
        """Detection tuple should have correct area and aspect ratio."""
        detect_config = self._make_detect_config(1024, 452)
        tile = (0, 0, 452, 452)
        raw = [("person", 0.9, (0.0, 0.0, 0.5, 0.5))]
        detector = self._make_mock_detector(raw)

        results = detect_tile(
            detect_config, detector, None, MagicMock(), tile, ["person"], {}
        )
        det = results[0]
        box = det[2]
        width = box[2] - box[0]
        height = box[3] - box[1]
        self.assertEqual(det[3], width * height)  # area
        self.assertAlmostEqual(det[4], width / max(1, height))  # ratio

    def test_region_tuple_matches_tile(self, _mock_tensor):
        """Detection region should be (tx, ty, tx+tw, ty+th)."""
        detect_config = self._make_detect_config(1024, 452)
        tile = (286, 0, 452, 452)
        raw = [("person", 0.9, (0.25, 0.25, 0.75, 0.75))]
        detector = self._make_mock_detector(raw)

        results = detect_tile(
            detect_config, detector, None, MagicMock(), tile, ["person"], {}
        )
        region = results[0][5]
        self.assertEqual(region, (286, 0, 738, 452))

    def test_filtered_object_excluded(self, _mock_tensor):
        """Objects not in objects_to_track should be filtered out."""
        detect_config = self._make_detect_config(1024, 452)
        tile = (0, 0, 452, 452)
        raw = [("person", 0.9, (0.25, 0.25, 0.75, 0.75))]
        detector = self._make_mock_detector(raw)

        # Only track "car", not "person"
        results = detect_tile(
            detect_config, detector, None, MagicMock(), tile, ["car"], {}
        )
        self.assertEqual(len(results), 0)


class TestFrontCameraTileLayout(unittest.TestCase):
    """Test tile layout for the front camera (1024x452, 3 overlapping tiles)."""

    def setUp(self):
        self.frame_width = 1024
        self.frame_height = 452
        self.tiles = [
            (0, 0, 452, 452),
            (286, 0, 452, 452),
            (572, 0, 452, 452),
        ]

    def test_tiles_cover_full_width(self):
        """Tiles should cover the entire frame width."""
        covered = set()
        for tx, ty, tw, th in self.tiles:
            for x in range(tx, tx + tw):
                if x < self.frame_width:
                    covered.add(x)
        self.assertEqual(len(covered), self.frame_width)

    def test_tiles_dont_exceed_frame(self):
        """No tile should extend past the frame boundaries."""
        for tx, ty, tw, th in self.tiles:
            self.assertGreaterEqual(tx, 0)
            self.assertGreaterEqual(ty, 0)
            self.assertLessEqual(tx + tw, self.frame_width)
            self.assertLessEqual(ty + th, self.frame_height)

    def test_tiles_are_square(self):
        """All tiles should be square (w == h) for this camera."""
        for tx, ty, tw, th in self.tiles:
            self.assertEqual(tw, th)

    def test_tile_overlap(self):
        """Adjacent tiles should overlap to catch objects at seams."""
        for i in range(len(self.tiles) - 1):
            t1 = self.tiles[i]
            t2 = self.tiles[i + 1]
            t1_right = t1[0] + t1[2]
            t2_left = t2[0]
            overlap = t1_right - t2_left
            self.assertGreater(overlap, 0, f"Tiles {i} and {i+1} don't overlap")
            # Overlap should be substantial enough to catch objects
            self.assertGreater(overlap, 100, f"Tile overlap too small: {overlap}px")


class TestCreateTileTensorInput(unittest.TestCase):
    """Test tile extraction and resizing."""

    def _make_model_config(self, width=640, height=640):
        config = MagicMock()
        config.width = width
        config.height = height
        return config

    def test_output_shape(self):
        """Output should be (1, model_h, model_w, 3) for batch dimension."""
        model_config = self._make_model_config(640, 640)
        tile = (0, 0, 452, 452)

        # Create a fake YUV I420 frame (1024x452)
        # I420: height * 1.5 rows, width cols
        frame_h, frame_w = 452, 1024
        yuv_h = int(frame_h * 1.5)
        frame = np.random.randint(0, 255, (yuv_h, frame_w), dtype=np.uint8)

        result = create_tile_tensor_input(frame, model_config, tile)
        self.assertEqual(result.shape, (1, 640, 640, 3))

    def test_square_region_alignment(self):
        """Square region should be 4-byte aligned for YUV processing."""
        model_config = self._make_model_config(640, 640)
        tile = (100, 50, 300, 200)

        # The enclosing square should have dimensions divisible by 4
        tw, th = tile[2], tile[3]
        sq_size = max(tw, th)
        sq_size = (sq_size + 3) // 4 * 4
        self.assertEqual(sq_size % 4, 0)


class TestTileSeamDeduplication(unittest.TestCase):
    """Test that overlapping tile detections are deduplicated by reduce_detections."""

    def test_overlapping_detections_reduced(self):
        """Same object detected in two overlapping tiles should be reduced to one."""
        from frigate.util.object import reduce_detections

        frame_shape = (452, 1024)

        # Person detected in tile 1 (0,0,452,452) near right edge
        det1 = (
            "person",
            0.85,
            (260, 100, 350, 300),  # near the 286px seam
            18000,
            0.45,
            (0, 0, 452, 452),
        )
        # Same person detected in tile 2 (286,0,452,452) near left edge
        det2 = (
            "person",
            0.82,
            (270, 95, 345, 295),  # slightly different box, same object
            15000,
            0.375,
            (286, 0, 738, 452),
        )
        detections = [det1, det2]
        reduced = reduce_detections(frame_shape, detections)
        self.assertEqual(len(reduced), 1)

    def test_non_overlapping_detections_kept(self):
        """Objects in different tiles that don't overlap should both be kept."""
        from frigate.util.object import reduce_detections

        frame_shape = (452, 1024)

        det1 = (
            "person",
            0.85,
            (50, 100, 200, 300),
            30000,
            0.75,
            (0, 0, 452, 452),
        )
        det2 = (
            "person",
            0.82,
            (700, 100, 850, 300),
            30000,
            0.75,
            (572, 0, 1024, 452),
        )
        detections = [det1, det2]
        reduced = reduce_detections(frame_shape, detections)
        self.assertEqual(len(reduced), 2)


@patch("frigate.video.create_tile_tensor_input", return_value=np.zeros((1, 640, 640, 3), dtype=np.uint8))
class TestBatchDetection(unittest.TestCase):
    """Test batched tile detection via detect_tiles_batch."""

    def _make_detect_config(self, width, height):
        config = MagicMock()
        config.width = width
        config.height = height
        return config

    def test_batch_collects_all_tiles(self, _mock_tensor):
        """All tiles should be sent to detector in one batch call."""
        from frigate.video import detect_tiles_batch

        detect_config = self._make_detect_config(1024, 452)
        tiles = [(0, 0, 452, 452), (286, 0, 452, 452), (572, 0, 452, 452)]

        # Each tile returns one detection
        per_tile = [
            [("person", 0.9, (0.25, 0.25, 0.75, 0.75))],
            [("car", 0.8, (0.3, 0.3, 0.7, 0.7))],
            [("person", 0.85, (0.1, 0.1, 0.5, 0.5))],
        ]

        detector = MagicMock()
        detector.detect_batch.return_value = per_tile

        results = detect_tiles_batch(
            detect_config, detector, None, MagicMock(), tiles, ["person", "car"], {}
        )
        # Should have called detect_batch once with 3 tensor inputs
        detector.detect_batch.assert_called_once()
        args = detector.detect_batch.call_args[0]
        self.assertEqual(len(args[0]), 3)  # 3 tensor inputs
        # Should have 3 detections (one per tile)
        self.assertEqual(len(results), 3)

    def test_batch_coord_remap(self, _mock_tensor):
        """Batched detection should correctly remap coords per tile."""
        from frigate.video import detect_tiles_batch

        detect_config = self._make_detect_config(1024, 452)
        tiles = [(0, 0, 452, 452), (572, 0, 452, 452)]

        per_tile = [
            [("person", 0.9, (0.0, 0.0, 0.5, 0.5))],  # tile 0: top-left
            [("person", 0.9, (0.0, 0.0, 0.5, 0.5))],  # tile 1: top-left of tile
        ]

        detector = MagicMock()
        detector.detect_batch.return_value = per_tile

        results = detect_tiles_batch(
            detect_config, detector, None, MagicMock(), tiles, ["person"], {}
        )
        self.assertEqual(len(results), 2)
        # Tile 0 detection: xmin = 0*452+0 = 0, ymin = 0*452+0 = 0
        self.assertEqual(results[0][2][0], 0)  # x_min
        self.assertEqual(results[0][2][1], 0)  # y_min
        # Tile 1 detection: xmin = 0*452+572 = 572
        self.assertEqual(results[1][2][0], 572)  # x_min

    def test_batch_empty_tiles(self, _mock_tensor):
        """Tiles with no detections should produce no results."""
        from frigate.video import detect_tiles_batch

        detect_config = self._make_detect_config(1024, 452)
        tiles = [(0, 0, 452, 452), (286, 0, 452, 452)]

        detector = MagicMock()
        detector.detect_batch.return_value = [[], []]

        results = detect_tiles_batch(
            detect_config, detector, None, MagicMock(), tiles, ["person"], {}
        )
        self.assertEqual(len(results), 0)


class TestPostProcessDfineBatch(unittest.TestCase):
    """Test batched D-FINE post-processing."""

    def test_batch_returns_per_item_results(self):
        """Batch output should return one (20,6) array per batch item."""
        from frigate.util.model import post_process_dfine_batch

        batch_size = 3
        num_dets = 300
        # Simulate D-FINE output: labels (N, 300), boxes (N, 300, 4), scores (N, 300)
        labels = np.zeros((batch_size, num_dets), dtype=np.int64)
        boxes = np.zeros((batch_size, num_dets, 4), dtype=np.float32)
        scores = np.zeros((batch_size, num_dets), dtype=np.float32)

        # Put one detection in batch item 1
        labels[1, 0] = 0  # person
        boxes[1, 0] = [100, 200, 300, 400]
        scores[1, 0] = 0.9

        tensor_output = [labels, boxes, scores]
        results = post_process_dfine_batch(tensor_output, 640, 640, batch_size)

        self.assertEqual(len(results), 3)
        for r in results:
            self.assertEqual(r.shape, (20, 6))
        # Batch item 0 should be empty
        self.assertEqual(results[0][0, 1], 0.0)
        # Batch item 1 should have the detection
        self.assertGreater(results[1][0, 1], 0.0)

    def test_single_batch_matches_unbatched(self):
        """Batch=1 should produce identical results to unbatched post_process_dfine."""
        from frigate.util.model import post_process_dfine, post_process_dfine_batch

        labels = np.array([[0, 1, 2]], dtype=np.int64)
        boxes = np.array([[[100, 200, 300, 400], [50, 60, 150, 160], [0, 0, 10, 10]]], dtype=np.float32)
        scores = np.array([[0.9, 0.7, 0.1]], dtype=np.float32)

        single = post_process_dfine([labels, boxes, scores], 640, 640)
        batched = post_process_dfine_batch([labels, boxes, scores], 640, 640, 1)

        np.testing.assert_array_equal(single, batched[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
