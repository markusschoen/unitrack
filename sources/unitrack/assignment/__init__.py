"""
This package implements modules that solve a Linear Assignment Problem (LAP),
where the minimum cost must be computed over a cost-matrix.
"""

from __future__ import annotations

from ._auction import *  # noqa: F403
from ._base import *  # noqa: F403
from ._greedy import *  # noqa: F403
from ._hungarian import *  # noqa: F403
from ._jonker import *  # noqa: F403
from ._utils import *  # noqa: F403
