# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import operator
import pickle

import earthkit.data as ekd
import numpy as np
import pandas as pd
import pytest

from anemoi.transform.fields import (
    _OPERATORS,
    EarthkitField,
    EarthkitFieldList,
    Field,
    FieldList,
    ensure_anemoi,
    ensure_earthkit,
)


def _spec(variable, values):
    return {
        "values": np.array(values, dtype=float),
        "geography": {"latitudes": np.array([0.0, 0.0, 1.0, 1.0]), "longitudes": np.array([0.0, 1.0, 0.0, 1.0])},
        "parameter": {"variable": variable},
    }


@pytest.fixture
def earthkit_fieldlist():
    return ekd.from_source("list-of-dicts", [_spec("a", [1, 2, 3, 4]), _spec("b", [5, 6, 7, 8])]).to_fieldlist()


@pytest.fixture
def fieldlist(earthkit_fieldlist):
    return ensure_anemoi(earthkit_fieldlist)


def test_ensure_anemoi(earthkit_fieldlist):
    fieldlist = ensure_anemoi(earthkit_fieldlist)
    assert isinstance(fieldlist, FieldList)
    assert isinstance(ensure_anemoi(earthkit_fieldlist[0]), Field)
    assert ensure_anemoi(fieldlist) is fieldlist

    df = pd.DataFrame()
    assert ensure_anemoi(df) is df

    with pytest.raises(TypeError):
        ensure_anemoi([1, 2])


def test_ensure_earthkit(fieldlist, earthkit_fieldlist):
    assert ensure_earthkit(fieldlist) is earthkit_fieldlist
    assert isinstance(ensure_earthkit(fieldlist[0]), EarthkitField)
    assert ensure_earthkit(earthkit_fieldlist) is earthkit_fieldlist

    df = pd.DataFrame()
    assert ensure_earthkit(df) is df

    with pytest.raises(TypeError):
        ensure_earthkit(None)


def test_pass_through_stays_wrapped(fieldlist):
    field = fieldlist[0]

    assert isinstance(fieldlist.sel(**{"parameter.variable": "a"}), FieldList)
    assert isinstance(fieldlist.order_by("parameter.variable"), FieldList)
    assert isinstance(fieldlist[0:1], FieldList)
    assert all(isinstance(f, Field) for f in fieldlist)
    assert isinstance(field.set(**{"parameter.variable": "c"}), Field)
    assert isinstance(field.to_fieldlist(), FieldList)

    # values that are not fields or fieldlists are passed through unchanged
    assert field.parameter.variable() == "a"
    assert isinstance(field.to_numpy(), np.ndarray)
    assert len(fieldlist) == 2


@pytest.mark.parametrize("name", ["__add__", "__sub__", "__mul__", "__truediv__", "__pow__", "__lt__", "__ne__"])
def test_binary_operators_stay_wrapped(fieldlist, name):
    field = fieldlist[0]
    for result in (
        getattr(operator, name)(field, 2),
        getattr(operator, name)(2, field),
        getattr(operator, name)(field, fieldlist[1]),
        getattr(operator, name)(field, ensure_earthkit(fieldlist[1])),
    ):
        assert isinstance(result, Field)

    assert isinstance(getattr(operator, name)(fieldlist, 2), FieldList)


def test_unary_operators_stay_wrapped(fieldlist):
    field = fieldlist[0]
    assert isinstance(-field, Field)
    assert isinstance(+field, Field)
    assert isinstance(-fieldlist, FieldList)
    np.testing.assert_array_equal((-field).to_numpy(), -field.to_numpy())


def test_operator_values(fieldlist):
    a, b = fieldlist
    np.testing.assert_array_equal((a + b).to_numpy(), a.to_numpy() + b.to_numpy())
    np.testing.assert_array_equal((10 - a).to_numpy(), 10 - a.to_numpy())


def test_eq_and_hash_follow_earthkit(fieldlist):
    field = fieldlist[0]
    same = ensure_anemoi(ensure_earthkit(field))
    assert field == same
    assert hash(field) == hash(same)
    assert field == ensure_earthkit(field)
    assert not (fieldlist[0] == fieldlist[1])


def test_pickle(fieldlist):
    result = pickle.loads(pickle.dumps(fieldlist))
    assert isinstance(result, FieldList)
    assert isinstance(result[0], Field)
    np.testing.assert_array_equal(result[0].to_numpy(), fieldlist[0].to_numpy())


def _dunders(cls):
    ignored = {
        "__init__",
        "__new__",
        "__init_subclass__",
        "__subclasshook__",
        "__class_getitem__",
        "__getstate__",
        "__setstate__",
        "__reduce__",
        "__reduce_ex__",
    }
    names = set()
    for klass in cls.__mro__:
        if klass is object:
            continue
        for name, value in vars(klass).items():
            if name.startswith("__") and name.endswith("__") and callable(value) and name not in ignored:
                names.add(name)
    return names


@pytest.mark.parametrize("wrapper, earthkit_type", [(Field, "field"), (FieldList, "fieldlist")])
def test_wrappers_define_every_earthkit_dunder(earthkit_fieldlist, wrapper, earthkit_type):
    """Fails when earthkit-data adds a special method that the wrapper does not define (results would not be wrapped)."""
    earthkit = earthkit_fieldlist if earthkit_type == "fieldlist" else earthkit_fieldlist[0]
    missing = sorted(name for name in _dunders(type(earthkit)) if name not in _dunders(wrapper))
    assert not missing


def test_operators_cover_earthkit():
    assert set(_OPERATORS) <= _dunders(EarthkitField)


# The public earthkit-data API, as of earthkit-data 1.4.0. When it changes,
# check whether the wrappers need to override the new or changed methods.
EARTHKIT_FIELD_API = [
    "array_namespace",
    "data",
    "default_ls_keys",
    "describe",
    "ensemble",
    "from_components",
    "from_dict",
    "from_field",
    "geography",
    "get",
    "head",
    "labels",
    "ls",
    "message",
    "metadata",
    "parameter",
    "proc",
    "set",
    "shape",
    "sync",
    "tail",
    "time",
    "to_array",
    "to_array_field",
    "to_field",
    "to_fieldlist",
    "to_numpy",
    "to_pandas",
    "to_target",
    "to_xarray",
    "values",
    "vertical",
]

EARTHKIT_FIELDLIST_API = [
    "batched",
    "data",
    "describe",
    "from_fields",
    "geography",
    "get",
    "graph",
    "group_by",
    "head",
    "ignore",
    "ls",
    "metadata",
    "mutate",
    "mutate_source",
    "name",
    "order_by",
    "parent",
    "sel",
    "set",
    "source_filename",
    "tail",
    "to_array",
    "to_cube",
    "to_data_object",
    "to_fieldlist",
    "to_numpy",
    "to_target",
    "to_tensor",
    "unique",
    "values",
]


@pytest.mark.parametrize(
    "earthkit_class, expected", [(EarthkitField, EARTHKIT_FIELD_API), (EarthkitFieldList, EARTHKIT_FIELDLIST_API)]
)
def test_earthkit_public_api_unchanged(earthkit_class, expected):
    assert sorted(name for name in dir(earthkit_class) if not name.startswith("_")) == expected


def test_earthkit_unique_build_remapping_still_broken():
    """Fails once earthkit-data fixes build_remapping: then remove the fix in anemoi.transform._earthkit_fixes."""
    from earthkit.data.utils import unique

    from anemoi.transform import _earthkit_fixes

    assert _earthkit_fixes._original_unique_build_remapping({"a": "{b}"}, None) is None
    assert unique.build_remapping({"a": "{b}"}, None) is not None
