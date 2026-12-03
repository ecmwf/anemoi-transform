# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from typing import TYPE_CHECKING
from typing import Any

from earthkit.data.field.component.parameter import create_parameter
from earthkit.data.field.component.vertical import create_vertical
from earthkit.utils.units import Units

from anemoi.transform.metadata import LEVEL_TYPE_TO_LEVTYPE
from anemoi.transform.metadata import mars_to_component
from anemoi.transform.variables import TimeProcessing

if TYPE_CHECKING:
    from anemoi.transform.variables import Variable

# MARS keys recorded for retrieval and GRIB encoding.
MARS_KEYS = ("param", "levtype", "levelist", "step", "number")


def variable_from_field(cls: type["Variable"], name: str, field: Any) -> "Variable":
    """Build a variable from an earthkit-data field.

    Parameters
    ----------
    cls : type[Variable]
        The class to instantiate.
    name : str
        The name of the variable.
    field : Any
        The earthkit-data field.

    Returns
    -------
    Variable
        The variable.
    """
    parameter = {"variable": name}
    if (units := field.get("parameter.units", default=None)) is not None:
        parameter["units"] = Units.from_any(units)

    vertical = None
    if field.get("vertical.level_type", default=None) is not None:
        vertical = create_vertical(field.vertical.to_dict())

    mars = {key: field.get(mars_to_component(key), default=None) for key in MARS_KEYS}
    mars["param"] = name
    mars["levtype"] = LEVEL_TYPE_TO_LEVTYPE.get(mars["levtype"])
    mars = {key: value for key, value in mars.items() if value is not None}

    return cls(
        name,
        parameter=create_parameter(parameter),
        vertical=vertical,
        proc=TimeProcessing.from_field(field),
        encoding={"grib": dict(mars)},
        retrieval={"mars": mars},
    )
