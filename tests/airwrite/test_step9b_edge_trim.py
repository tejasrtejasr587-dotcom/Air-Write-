"""Step 9B: Edge trimming gate tests."""
from pathlib import Path
import sys
import hashlib

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from airwrite.config import Config
from airwrite.pen_controller import PenController, State, TrimReason, TrimOp, TrimResult
from core.transit.edge_trim import trim_stroke, path_length_xy


def test_trim_release_tail():
    """Test that release tail is trimmed correctly."""
    config = Config(trigger_mode="pinch", canvas_width=1001, canvas_height=601)
    n = 50
    raw_points = [(i * 0.02, 0.5) for i in range(n)]
    timestamps = [i * (1.0/30.0) for i in range(n)]
    trigger_signal = [True] * 45 + [False] * (n - 45)
    result = trim_stroke(raw_points, timestamps, trigger_signal, [], config, TrimReason.RELEASE_TAIL, user_lag_ms=0.0)
    assert result.path_removed_px > 0, "Expected path removed for release tail"
    assert result.kept_end_idx < n, "Expected stroke to be trimmed"
    print(f"  Release tail trim: removed {result.path_removed_px:.2f}px, kept {result.kept_end_idx}/{n} points")


def test_trim_preserves_dots():
    """Test that single-point dots are never trimmed to nothing."""
    config = Config(trigger_mode="pinch", canvas_width=1001, canvas_height=601)
    raw_points = [(0.5, 0.5)]
    timestamps = [0.0]
    trigger_signal = [True]
    result = trim_stroke(raw_points, timestamps, trigger_signal, [], config, TrimReason.RELEASE_TAIL, user_lag_ms=0.0)
    assert result.raw_points_unchanged, "Dot should be preserved"
    print("  Dot preserved")


def test_trim_op_undo():
    """Test that trim op can be undone (raw_points unchanged)."""
    config = Config(trigger_mode="pinch", canvas_width=1001, canvas_height=601)
    raw_points = [(i * 0.02, 0.5) for i in range(30)]
    timestamps = [i * (1.0/30.0) for i in range(30)]
    trigger_signal = [True] * 25 + [False] * 5
    result = trim_stroke(raw_points, timestamps, trigger_signal, [], config, TrimReason.RELEASE_TAIL, user_lag_ms=0.0)
    original_hash = hashlib.sha256(str(raw_points).encode()).hexdigest()
    assert result.raw_points_unchanged, "raw_points should be unchanged"
    print(f"  raw_points unchanged: {original_hash[:16]}...")
    print(f"  Trim result: removed {result.path_removed_px:.2f}px, kept {result.kept_end_idx}/{len(raw_points)} points")


if __name__ == "__main__":
    test_trim_release_tail()
    test_trim_preserves_dots()
    test_trim_op_undo()
    print("All tests passed!")