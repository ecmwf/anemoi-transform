# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Fixes applied to earthkit-data itself when anemoi.transform.fields is imported."""

from typing import Any

import earthkit.data.utils.unique as _ekd_unique
from earthkit.data.core.order import build_remapping

# earthkit fix (earthkit-data 1.4.0): earthkit.data.utils.unique.build_remapping always returns None.
_original_unique_build_remapping = _ekd_unique.build_remapping


def _unique_build_remapping(remapping: Any, patch: Any) -> Any:
    if remapping is not None or patch is not None:
        return build_remapping(remapping, patch)
    return None


_ekd_unique.build_remapping = _unique_build_remapping
