# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Minimal init that exposes AV-RVQ helpers without pulling in fairseq."""

from .av_rvq import *  # noqa: F401,F403

__all__ = []
__all__ += [name for name in globals() if not name.startswith("_")]
