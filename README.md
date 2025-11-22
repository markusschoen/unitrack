# Unified Tracking in PyTorch

This package is a robust object tracking framework for PyTorch. 
t facilitates multi-stage and cascaded tracking algorithms under various modular configurations and assignment algorithms. 
This open-source implementation is designed to facilitate research in computer vision and machine learning.

## Installation

Ensure your environment meets the following requirements:

- `python >= 3.11`
- `torch >= 2.2`

Install via PyPI using the following command:

```bash
pip install unitrack
```

## Usage

The following example demonstrates object tracking across a sequence with detections that have `category` and `position` fields. 
This script tracks objects, updates internal state buffers for each frame, and prints the assigned IDs.

```python3
import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from torch import nn
import unitrack

# Detections from 10 video frames having fields `category` and `position`.
dtype = torch.float32
frames = [
    {
        "category": torch.ones(1 + frame * 2, dtype=torch.long),
        "position": (torch.arange(1 + frame * 2, dtype=dtype)).unsqueeze(1),
    }
    for frame in range(10)
]

# Multi-stage tracker with two value fields that map the detections' data
# where the association stage calculates the Euclidean distance of the 
# positions between frames and subsequently performs a Jonker-Volgenant 
# assignment using the resulting cost matrix
tracker = unitrack.MultiStageTracker(
    fields=[
        TensorDictModule(nn.Identity(), in_keys=["position"], out_keys=["position"]),
        TensorDictModule(nn.Identity(), in_keys=["category"], out_keys=["category"]),
    ],
    stages=[
        unitrack.stages.Association(
            cost=unitrack.costs.CDist("position"), 
            assignment=unitrack.assignment.Jonker(10)
        )
    ],
)

# Tracking memory that stores the relevant information to compute the
# cost matrix in the module buffers. States are observed at each frame,
# where in this case no state prediction is performed.
memory = unitrack.TrackletMemory(
    states={
        "position": unitrack.states.Value(dtype, shape=(1,)),
        "category": unitrack.states.Value(dtype=torch.long),
    }
)

# Iterate over frames, performing state observation, tracking and state
# propagation at every step.
for frame, detections in enumerate(frames):
    # Create a TensorDict from detections
    det_amt = 1 + frame * 2
    det = TensorDict.from_dict(detections, batch_size=[det_amt], device="cpu")
    
    # Read the states from memory. This can be extended to 
    # run a prediction step (e.g. Kalman filter) 
    ctx, obs = memory.read(frame)
    
    # Assign detections in the current frame to observations of
    # the state memory, giving an updated observations object
    # and the remaining unassigned new detections.
    obs, new = tracker(ctx, obs, det, det_amt)
    
    # Update the tracking memory. Buffers are updated to match
    # the data in `obs`, and new IDs are generated for detection
    # data that could not be assigned in `new`. The returned tensor
    # contains ordered tracklet IDs for the detections assigned
    # to the frame context `ctx`.
    ids = memory.write(ctx, obs, new)

    print(f"Assigned tracklet IDs {ids.tolist()} @ frame {frame}")
```

### Advanced Example: Tracking Moving Objects

This example demonstrates realistic object tracking where detections are associated across frames based on their proximity and category, simulating three moving objects:

```python3
import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from torch import nn
import unitrack

# Simulate 3 moving objects across 10 frames
# Object 1: moves from x=10 to x=19 (category 1)
# Object 2: moves from x=30 to x=39 (category 2)
# Object 3: moves from x=50 to x=59 (category 1, appears at frame 3)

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
    
    frames.append({
        "position": torch.tensor(positions, dtype=dtype),
        "category": torch.tensor(categories, dtype=torch.long),
    })

# Multi-stage tracker combining category gating with position distance
tracker = unitrack.MultiStageTracker(
    fields=[
        TensorDictModule(nn.Identity(), in_keys=["position"], out_keys=["position"]),
        TensorDictModule(nn.Identity(), in_keys=["category"], out_keys=["category"]),
    ],
    stages=[
        unitrack.stages.Association(
            # Combine multiple costs: gate by category, then distance
            cost=unitrack.costs.Reduce(
                costs=[
                    unitrack.costs.GateCost("category"),  # Prevent cross-category matching
                    unitrack.costs.CDist("position"),     # Euclidean distance
                ],
                method="sum"
            ),
            assignment=unitrack.assignment.Jonker(threshold=5.0)
        )
    ],
)

# Tracking memory with tolerance for temporary occlusions
memory = unitrack.TrackletMemory(
    states={
        "position": unitrack.states.Value(dtype, shape=(1,)),
        "category": unitrack.states.Value(dtype=torch.long),
    },
    max_lost=2,  # Keep tracks alive for up to 2 frames without detection
)

# Track objects across frames
for frame, detections in enumerate(frames):
    det_amt = len(detections["position"])
    det = TensorDict.from_dict(detections, batch_size=[det_amt], device="cpu")
    
    ctx, obs = memory.read(frame)
    obs, new = tracker(ctx, obs, det, det_amt)
    ids = memory.write(ctx, obs, new)
    
    print(f"Frame {frame}: {ids.tolist()}")

# Output shows consistent track IDs:
# Frame 0: [1, 2]           - Two objects detected, assigned IDs 1 and 2
# Frame 1: [1, 2]           - Same objects tracked successfully
# Frame 2: [1, 2]           - Tracking continues
# Frame 3: [1, 2, 3]        - Third object appears, gets ID 3
# Frame 4-9: [1, 2, 3]      - All three objects tracked consistently
```

