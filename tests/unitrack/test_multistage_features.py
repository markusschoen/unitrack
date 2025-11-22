"""
Tests for multi-stage tracker with feature vectors and category gating.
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


def test_multistage_feature_category_position_tracking():
    """
    Test multi-stage tracker with:
    - Stage 1: Category-gated cosine distance on features
    - Stage 2: Euclidean distance on positions
    """
    feature_dim = 128
    dtype = torch.float32
    device = torch.device("cpu")

    # Create tracker
    tracker = MultiStageTracker(
        fields=[
            TensorDictModule(
                nn.Identity(), in_keys=["features"], out_keys=["features"]
            ),
            TensorDictModule(
                nn.Identity(), in_keys=["category"], out_keys=["category"]
            ),
            TensorDictModule(
                nn.Identity(), in_keys=["position"], out_keys=["position"]
            ),
        ],
        stages=[
            # Stage 1: Category-gated cosine distance on features
            stages.Association(
                cost=costs.Reduce(
                    costs=[
                        costs.GateCost("category"),
                        costs.Cosine("features"),
                    ],
                    method="sum",
                ),
                assignment=assignment.Jonker(threshold=40.0),
            ),
            # Stage 2: Euclidean distance on positions
            stages.Association(
                cost=costs.CDist("position", p_norm=2.0),
                assignment=assignment.Jonker(threshold=10.0),
            ),
        ],
    )

    # Create memory
    memory = TrackletMemory(
        states={
            "features": states.Value(dtype, shape=(feature_dim,)),
            "category": states.Value(torch.long),
            "position": states.Value(dtype, shape=(2,)),
        },
        max_lost=2,
    )

    # Generate test data with consistent feature vectors per object
    # to ensure proper tracking
    torch.manual_seed(42)
    feat1 = torch.randn(feature_dim)
    feat1 = feat1 / feat1.norm()
    feat2 = torch.randn(feature_dim)
    feat2 = feat2 / feat2.norm()
    feat3 = torch.randn(feature_dim)
    feat3 = feat3 / feat3.norm()

    frames = []
    for frame in range(5):
        if frame < 2:
            # First 2 frames: 2 objects
            features = torch.stack([feat1, feat2])
            categories = torch.tensor([0, 1], dtype=torch.long)
            positions = torch.tensor(
                [[10.0 + frame * 2, 20.0], [50.0, 20.0 + frame * 2]], dtype=dtype
            )
        else:
            # Frames 2+: 3 objects (third object appears)
            features = torch.stack([feat1, feat2, feat3])
            categories = torch.tensor([0, 1, 0], dtype=torch.long)
            positions = torch.tensor(
                [
                    [10.0 + frame * 2, 20.0],
                    [50.0, 20.0 + frame * 2],
                    [30.0 + frame, 40.0 + frame],
                ],
                dtype=dtype,
            )

        frames.append(
            {
                "features": features,
                "category": categories,
                "position": positions,
            }
        )

    # Track through frames
    track_history = []
    for frame_idx, detections in enumerate(frames):
        num_detections = len(detections["position"])
        det = TensorDict.from_dict(
            detections, batch_size=[num_detections], device=device
        )  # type: ignore[arg-type]

        ctx, obs = memory.read(frame_idx)
        obs, new = tracker(ctx, obs, det, num_detections)
        ids = memory.write(ctx, obs, new)

        track_history.append(ids.tolist())

        # Basic assertions
        assert len(ids) == num_detections
        assert isinstance(ids, torch.Tensor)
        assert torch.all(ids > 0)

    # Verify first 2 frames have 2 objects with consistent IDs
    assert len(track_history[0]) == 2
    assert len(track_history[1]) == 2
    first_two_ids = set(track_history[0])
    assert set(track_history[1]) == first_two_ids

    # Verify frames 2+ have 3 objects
    for i in range(2, 5):
        assert len(track_history[i]) == 3

    # Verify first two objects maintain their IDs throughout
    for frame_ids in track_history:
        assert first_two_ids.issubset(set(frame_ids))

    # Verify third object gets a new ID and keeps it
    third_object_id = set(track_history[2]) - first_two_ids
    assert len(third_object_id) == 1
    third_object_id = list(third_object_id)[0]

    for frame_ids in track_history[3:]:
        assert third_object_id in frame_ids


def test_category_gate_prevents_cross_category_matching():
    """
    Test that category gating prevents matching objects with different categories,
    even if they have similar features.
    """
    feature_dim = 64
    dtype = torch.float32
    device = torch.device("cpu")

    tracker = MultiStageTracker(
        fields=[
            TensorDictModule(
                nn.Identity(), in_keys=["features"], out_keys=["features"]
            ),
            TensorDictModule(
                nn.Identity(), in_keys=["category"], out_keys=["category"]
            ),
            TensorDictModule(
                nn.Identity(), in_keys=["position"], out_keys=["position"]
            ),
        ],
        stages=[
            stages.Association(
                cost=costs.Reduce(
                    costs=[
                        costs.GateCost("category"),
                        costs.Cosine("features"),
                    ],
                    method="sum",
                ),
                assignment=assignment.Jonker(threshold=40.0),
            ),
            stages.Association(
                cost=costs.CDist("position", p_norm=2.0),
                assignment=assignment.Jonker(threshold=10.0),
            ),
        ],
    )

    memory = TrackletMemory(
        states={
            "features": states.Value(dtype, shape=(feature_dim,)),
            "category": states.Value(torch.long),
            "position": states.Value(dtype, shape=(2,)),
        },
    )

    # Create identical features for two objects with different categories
    torch.manual_seed(123)
    feat_shared = torch.randn(feature_dim)
    feat_shared = feat_shared / feat_shared.norm()

    # Frame 0: Two objects at different positions, different categories, same features
    frame0 = {
        "features": torch.stack([feat_shared, feat_shared]),
        "category": torch.tensor([0, 1], dtype=torch.long),
        "position": torch.tensor([[10.0, 20.0], [50.0, 60.0]], dtype=dtype),
    }

    # Frame 1: Same setup, positions moved slightly
    frame1 = {
        "features": torch.stack([feat_shared, feat_shared]),
        "category": torch.tensor([0, 1], dtype=torch.long),
        "position": torch.tensor([[12.0, 22.0], [52.0, 62.0]], dtype=dtype),
    }

    frames = [frame0, frame1]

    ids_history = []
    for frame_idx, detections in enumerate(frames):
        num_detections = len(detections["position"])
        det = TensorDict.from_dict(
            detections, batch_size=[num_detections], device=device
        )  # type: ignore[arg-type]

        ctx, obs = memory.read(frame_idx)
        obs, new = tracker(ctx, obs, det, num_detections)
        ids = memory.write(ctx, obs, new)

        ids_history.append(ids.tolist())

    # Both frames should have 2 objects
    assert len(ids_history[0]) == 2
    assert len(ids_history[1]) == 2

    # IDs should be consistent across frames (category gate prevents wrong matches,
    # position-based matching in stage 2 ensures correct tracking)
    assert set(ids_history[0]) == set(ids_history[1])


def test_multistage_with_many_objects():
    """Test multi-stage tracker with more objects to ensure scalability."""
    feature_dim = 32
    dtype = torch.float32
    device = torch.device("cpu")
    num_objects = 10
    num_frames = 5

    tracker = MultiStageTracker(
        fields=[
            TensorDictModule(
                nn.Identity(), in_keys=["features"], out_keys=["features"]
            ),
            TensorDictModule(
                nn.Identity(), in_keys=["category"], out_keys=["category"]
            ),
            TensorDictModule(
                nn.Identity(), in_keys=["position"], out_keys=["position"]
            ),
        ],
        stages=[
            stages.Association(
                cost=costs.Reduce(
                    costs=[
                        costs.GateCost("category"),
                        costs.Cosine("features"),
                    ],
                    method="sum",
                ),
                assignment=assignment.Jonker(threshold=40.0),
            ),
            stages.Association(
                cost=costs.CDist("position", p_norm=2.0),
                assignment=assignment.Jonker(threshold=10.0),
            ),
        ],
    )

    memory = TrackletMemory(
        states={
            "features": states.Value(dtype, shape=(feature_dim,)),
            "category": states.Value(torch.long),
            "position": states.Value(dtype, shape=(2,)),
        },
    )

    # Generate consistent features for each object
    torch.manual_seed(999)
    object_features = []
    for _ in range(num_objects):
        feat = torch.randn(feature_dim)
        feat = feat / feat.norm()
        object_features.append(feat)

    # Create frames
    frames = []
    for frame in range(num_frames):
        features = torch.stack(object_features)
        categories = torch.tensor(
            [i % 3 for i in range(num_objects)], dtype=torch.long
        )
        positions = torch.tensor(
            [[10.0 + i * 10.0 + frame * 1.5, 20.0 + frame * 1.5] for i in range(num_objects)],
            dtype=dtype,
        )

        frames.append(
            {
                "features": features,
                "category": categories,
                "position": positions,
            }
        )

    # Track through frames
    track_history = []
    for frame_idx, detections in enumerate(frames):
        num_detections = len(detections["position"])
        det = TensorDict.from_dict(
            detections, batch_size=[num_detections], device=device
        )  # type: ignore[arg-type]

        ctx, obs = memory.read(frame_idx)
        obs, new = tracker(ctx, obs, det, num_detections)
        ids = memory.write(ctx, obs, new)

        track_history.append(set(ids.tolist()))

        assert len(ids) == num_objects
        assert torch.all(ids > 0)

    # All frames should have the same set of IDs (all objects tracked consistently)
    first_frame_ids = track_history[0]
    for frame_ids in track_history[1:]:
        assert frame_ids == first_frame_ids
