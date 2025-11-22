r"""
Tests for ``unitrack.tracker``.
"""

from __future__ import annotations

import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from torch import nn
from unitrack import (
    MultiStageTracker,
    TrackletMemory,
    assignment,
    costs,
    stages,
    states,
)


def test_tracker():
    KEY_CATEGORY = "object_category"
    KEY_POSITION = "position_2d"

    device = torch.device("cpu")
    dtype = torch.float32

    with device:
        frames = [
            {
                KEY_CATEGORY: torch.ones(1 + frame * 2, dtype=torch.long),
                KEY_POSITION: (torch.arange(1 + frame * 2, dtype=dtype)).unsqueeze(1),
            }
            for frame in range(10)
        ]

    trk = MultiStageTracker(
        fields=[
            TensorDictModule(
                nn.Identity(), in_keys=[KEY_POSITION], out_keys=[KEY_POSITION]
            ),
            TensorDictModule(
                nn.Identity(), in_keys=[KEY_CATEGORY], out_keys=[KEY_CATEGORY]
            ),
        ],
        stages=[
            stages.Association(
                cost=costs.CDist(KEY_POSITION), assignment=assignment.Jonker(10)
            )
        ],
    )

    mem = TrackletMemory(
        states={
            KEY_POSITION: states.Value(dtype, shape=(1,)),
            KEY_CATEGORY: states.Value(dtype=torch.long),
        }
    )

    for frame, det_dict in enumerate(frames):
        det_amt = 1 + frame * 2
        det = TensorDict.from_dict(det_dict, batch_size=[det_amt], device=device)  # type: ignore[arg-type]

        ctx, obs = mem.read(frame)
        obs, new = trk(ctx, obs, det, det_amt)
        ids = mem.write(ctx, obs, new)

        assert len(ids) == len(det[KEY_POSITION])
        assert torch.all(
            ids == torch.arange(len(det[KEY_POSITION]), dtype=torch.long) + 1
        )
        assert isinstance(ids, torch.Tensor), type(ids)


def test_readme_basic_example():
    """Test the basic usage example from README."""
    dtype = torch.float32
    frames = [
        {
            "category": torch.ones(1 + frame * 2, dtype=torch.long),
            "position": (torch.arange(1 + frame * 2, dtype=dtype)).unsqueeze(1),
        }
        for frame in range(10)
    ]

    tracker = MultiStageTracker(
        fields=[
            TensorDictModule(
                nn.Identity(), in_keys=["position"], out_keys=["position"]
            ),
            TensorDictModule(
                nn.Identity(), in_keys=["category"], out_keys=["category"]
            ),
        ],
        stages=[
            stages.Association(
                cost=costs.CDist("position"), assignment=assignment.Jonker(10)
            )
        ],
    )

    memory = TrackletMemory(
        states={
            "position": states.Value(dtype, shape=(1,)),
            "category": states.Value(dtype=torch.long),
        }
    )

    for frame, detections in enumerate(frames):
        det_amt = 1 + frame * 2
        det = TensorDict.from_dict(detections, batch_size=[det_amt], device="cpu")  # type: ignore[arg-type]

        ctx, obs = memory.read(frame)
        obs, new = tracker(ctx, obs, det, det_amt)
        ids = memory.write(ctx, obs, new)

        # Verify IDs are assigned correctly
        assert len(ids) == det_amt
        assert isinstance(ids, torch.Tensor)
        assert ids.dtype == torch.long
        assert torch.all(ids > 0)


def test_readme_advanced_example():
    """Test the advanced tracking example from README with moving objects."""
    dtype = torch.float32
    num_frames = 10

    frames = []
    for frame in range(num_frames):
        positions = []
        categories = []

        # Object 1: always present, moves slowly
        positions.append([10.0 + frame])
        categories.append(1)

        # Object 2: always present, moves slowly
        positions.append([30.0 + frame])
        categories.append(2)

        # Object 3: appears from frame 3 onwards
        if frame >= 3:
            positions.append([50.0 + frame])
            categories.append(1)

        frames.append(
            {
                "position": torch.tensor(positions, dtype=dtype),
                "category": torch.tensor(categories, dtype=torch.long),
            }
        )

    tracker = MultiStageTracker(
        fields=[
            TensorDictModule(
                nn.Identity(), in_keys=["position"], out_keys=["position"]
            ),
            TensorDictModule(
                nn.Identity(), in_keys=["category"], out_keys=["category"]
            ),
        ],
        stages=[
            stages.Association(
                cost=costs.Reduce(
                    costs=[
                        costs.GateCost("category"),
                        costs.CDist("position"),
                    ],
                    method="sum",
                ),
                assignment=assignment.Jonker(threshold=5.0),
            )
        ],
    )

    memory = TrackletMemory(
        states={
            "position": states.Value(dtype, shape=(1,)),
            "category": states.Value(dtype=torch.long),
        },
        max_lost=2,
    )

    track_history = []
    for frame, detections in enumerate(frames):
        det_amt = len(detections["position"])
        det = TensorDict.from_dict(detections, batch_size=[det_amt], device="cpu")  # type: ignore[arg-type]

        ctx, obs = memory.read(frame)
        obs, new = tracker(ctx, obs, det, det_amt)
        ids = memory.write(ctx, obs, new)

        track_history.append(ids.tolist())

        # Basic assertions
        assert len(ids) == det_amt
        assert isinstance(ids, torch.Tensor)
        assert torch.all(ids > 0)

    # Verify tracking consistency
    # Frames 0-2: Should have 2 objects with consistent IDs
    assert len(track_history[0]) == 2
    assert len(track_history[1]) == 2
    assert len(track_history[2]) == 2
    assert track_history[0] == track_history[1] == track_history[2]

    # Frame 3+: Should have 3 objects
    assert len(track_history[3]) == 3
    assert len(track_history[9]) == 3

    # Verify IDs persist across frames
    # First two objects should maintain their IDs throughout
    first_two_ids = track_history[0]
    for frame_ids in track_history[1:]:
        assert frame_ids[0] == first_two_ids[0]  # First object ID consistent
        assert frame_ids[1] == first_two_ids[1]  # Second object ID consistent

    # Third object should have consistent ID from frame 3 onwards
    third_object_id = track_history[3][2]
    for frame_ids in track_history[4:]:
        assert frame_ids[2] == third_object_id
