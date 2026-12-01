# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import numpy as np
import pytest
from anemoi.utils.testing import skip_if_offline

from anemoi.transform import Field
from anemoi.transform import FieldList
from anemoi.transform.filters import create_filter_by_name as create_filter

from ..utils import SelectAndAddFieldSource
from ..utils import assert_fields_equal
from ..utils import collect_fields_by_param

MOCK_FIELD_METADATA = {
    "geography.distinct_latitudes": [10.0, 0.0, -10.0],
    "geography.distinct_longitudes": [20.0, 40.0, 60.0, 80.0],
    "time.valid_datetime": "2018-08-01T09:00:00Z",
}

R2M_VALUES = np.array([[0, 10, 20, 30], [40, 50, 60, 70], [80, 90, 100, 110]])
T2M_VALUES = np.array([[299, 295, 294, 291], [286, 269, 291, 291], [297, 299, 250, 238]])
Q2M_VALUES = np.array(
    [
        [0.0, 0.0020382843983213, 0.0030328053695092, 0.0041460924390494],
        [0.0037995906399138, 0.0013875242433219, 0.007505377077515, 0.0087464703870742],
        [0.0146151303517757, 0.0191325953775226, 0.0004603447218772, 0.0001570271615703],
    ]
)
D2M_VALUES = np.array(
    [
        [170.15730777, 262.02113729, 270.2148745, 273.19127971],
        [272.73039562, 259.95112967, 283.13080014, 285.45374602],
        [293.33820197, 297.23259971, 247.36689612, 235.17086978],
    ]
)
SP_VALUES = np.array([[80417, 79975, 101152, 92153], [97221, 99400, 102021, 102212], [101488, 98555, 101390, 91533]])

T_VALUES = {
    136: np.array(
        [[297.67, 295.83, 295.22, 292.19], [288.51, 269.26, 290.87, 291.02], [296.24, 298.50, 250.34, 244.79]]
    ),
    137: np.array(
        [[297.82, 294.65, 294.48, 291.79], [287.30, 269.31, 291.06, 291.21], [296.50, 298.53, 250.34, 243.16]]
    ),
}

Q_VALUES = {
    136: np.array(
        [
            [0.000967, 0.001873, 0.002905, 0.004181],
            [0.003655, 0.001024, 0.006701, 0.008176],
            [0.013856, 0.018466, 0.000482, 0.000268],
        ]
    ),
    137: np.array(
        [
            [0.000991, 0.001986, 0.002948, 0.004209],
            [0.003709, 0.001124, 0.006963, 0.008426],
            [0.013991, 0.018540, 0.000485, 0.000245],
        ]
    ),
}

# IFS A and B coeffients for level 137 - 129
AB_coefficients_files = {
    "A": [424.414063, 302.476563, 202.484375, 122.101563, 62.781250, 22.835938, 3.757813, 0.0, 0.0],
    "B": [0.969513, 0.975078, 0.980072, 0.984542, 0.988500, 0.991984, 0.995003, 0.997630, 1.000000],
}

# IFS A and B coeffients for level 137 - 129
AB_coefficients = {
    "A": [3.757813, 0.0, 0.0],
    "B": [0.995003, 0.997630, 1.000000],
}


@pytest.fixture
def relative_humidity_source(test_source):
    HEIGHT_LEVEL_RELATIVE_HUMIDITY_SPEC = [
        {"parameter.variable": "2r", "parameter.units": "%", "data.values": R2M_VALUES, **MOCK_FIELD_METADATA},
        {"parameter.variable": "sp", "parameter.units": "Pa", "data.values": SP_VALUES, **MOCK_FIELD_METADATA},
        {"parameter.variable": "2t", "parameter.units": "K", "data.values": T2M_VALUES, **MOCK_FIELD_METADATA},
    ]
    for level, values in T_VALUES.items():
        HEIGHT_LEVEL_RELATIVE_HUMIDITY_SPEC.append(
            {
                "parameter.variable": "t",
                "vertical.level_type": "hybrid",
                "vertical.level": level,
                "data.values": values,
                **MOCK_FIELD_METADATA,
            }
        )
    for level, values in Q_VALUES.items():
        HEIGHT_LEVEL_RELATIVE_HUMIDITY_SPEC.append(
            {
                "parameter.variable": "q",
                "vertical.level_type": "hybrid",
                "vertical.level": level,
                "data.values": values,
                **MOCK_FIELD_METADATA,
            }
        )
    return test_source(HEIGHT_LEVEL_RELATIVE_HUMIDITY_SPEC)


@pytest.fixture
def specific_humidity_source(test_source):
    HEIGHT_LEVEL_SPECIFIC_HUMIDITY_SPEC = [
        {"parameter.variable": "2sh", "parameter.units": "kg kg**-1", "data.values": Q2M_VALUES, **MOCK_FIELD_METADATA},
        {"parameter.variable": "sp", "parameter.units": "Pa", "data.values": SP_VALUES, **MOCK_FIELD_METADATA},
        {"parameter.variable": "2t", "parameter.units": "K", "data.values": T2M_VALUES, **MOCK_FIELD_METADATA},
    ]
    for level, values in T_VALUES.items():
        HEIGHT_LEVEL_SPECIFIC_HUMIDITY_SPEC.append(
            {
                "parameter.variable": "t",
                "vertical.level_type": "hybrid",
                "vertical.level": level,
                "data.values": values,
                **MOCK_FIELD_METADATA,
            }
        )
    for level, values in Q_VALUES.items():
        HEIGHT_LEVEL_SPECIFIC_HUMIDITY_SPEC.append(
            {
                "parameter.variable": "q",
                "vertical.level_type": "hybrid",
                "vertical.level": level,
                "data.values": values,
                **MOCK_FIELD_METADATA,
            }
        )
    return test_source(HEIGHT_LEVEL_SPECIFIC_HUMIDITY_SPEC)


@pytest.fixture
def specific_humidity_source_descending_levels(test_source):
    # As specific_humidity_source, but with the model level fields supplied in
    # descending level order, so that the filter has to sort them itself.
    HEIGHT_LEVEL_SPECIFIC_HUMIDITY_SPEC = [
        {"parameter.variable": "2sh", "parameter.units": "kg kg**-1", "data.values": Q2M_VALUES, **MOCK_FIELD_METADATA},
        {"parameter.variable": "sp", "parameter.units": "Pa", "data.values": SP_VALUES, **MOCK_FIELD_METADATA},
        {"parameter.variable": "2t", "parameter.units": "K", "data.values": T2M_VALUES, **MOCK_FIELD_METADATA},
    ]
    for level, values in sorted(T_VALUES.items(), reverse=True):
        HEIGHT_LEVEL_SPECIFIC_HUMIDITY_SPEC.append(
            {
                "parameter.variable": "t",
                "vertical.level_type": "hybrid",
                "vertical.level": level,
                "data.values": values,
                **MOCK_FIELD_METADATA,
            }
        )
    for level, values in sorted(Q_VALUES.items(), reverse=True):
        HEIGHT_LEVEL_SPECIFIC_HUMIDITY_SPEC.append(
            {
                "parameter.variable": "q",
                "vertical.level_type": "hybrid",
                "vertical.level": level,
                "data.values": values,
                **MOCK_FIELD_METADATA,
            }
        )
    return test_source(HEIGHT_LEVEL_SPECIFIC_HUMIDITY_SPEC)


@pytest.fixture
def dewpoint_temperature_source(test_source):
    HEIGHT_LEVEL_DEWPOINT_TEMPERATURE_SPEC = [
        {"parameter.variable": "2d", "parameter.units": "K", "data.values": D2M_VALUES, **MOCK_FIELD_METADATA},
        {"parameter.variable": "sp", "parameter.units": "Pa", "data.values": SP_VALUES, **MOCK_FIELD_METADATA},
    ]
    for level, values in T_VALUES.items():
        HEIGHT_LEVEL_DEWPOINT_TEMPERATURE_SPEC.append(
            {
                "parameter.variable": "t",
                "vertical.level_type": "hybrid",
                "vertical.level": level,
                "data.values": values,
                **MOCK_FIELD_METADATA,
            }
        )
    for level, values in Q_VALUES.items():
        HEIGHT_LEVEL_DEWPOINT_TEMPERATURE_SPEC.append(
            {
                "parameter.variable": "q",
                "vertical.level_type": "hybrid",
                "vertical.level": level,
                "data.values": values,
                **MOCK_FIELD_METADATA,
            }
        )
    return test_source(HEIGHT_LEVEL_DEWPOINT_TEMPERATURE_SPEC)


@skip_if_offline
def test_height_level_specific_humidity_to_relative_humidity_from_file(test_source):
    source = test_source("anemoi-transform/filters/input_single_level_specific_humidity_to_relative_humidity.grib")
    q_to_r_height = create_filter(
        "q_to_r_height",
        height=2,
        specific_humidity_at_height_level="2sh",
        relative_humidity_at_height_level="2r",
        temperature_at_height_level="2t",
        surface_pressure="sp",
        specific_humidity_at_model_levels="q",
        temperature_at_model_levels="t",
        model_level_AB=AB_coefficients_files,
    )

    pipeline = source | q_to_r_height

    input_fields = collect_fields_by_param(source)
    output_fields = collect_fields_by_param(pipeline)

    # check for expected params
    assert set(input_fields) == {"2sh", "2d", "2t", "sp", "t", "q"}
    assert set(output_fields) == {"2sh", "2d", "2t", "sp", "2r"}

    # test unchanged fields agree
    for param in ("2sh", "2d", "2t", "sp"):
        for input_field, output_field in zip(input_fields[param], output_fields[param]):
            assert_fields_equal(input_field, output_field)

    # test pipeline output matches known good output
    result = output_fields["2r"][0].to_numpy()
    expected_relative_humidity = test_source(
        "anemoi-transform/filters/single_level_relative_humidity.npy"
    ).ds.to_numpy()
    np.testing.assert_allclose(result, expected_relative_humidity)


def test_specific_humidity_to_relative_humidity(specific_humidity_source):
    q_to_r_height = create_filter(
        "q_to_r_height",
        height=2,
        specific_humidity_at_height_level="2sh",
        relative_humidity_at_height_level="2r",
        temperature_at_height_level="2t",
        surface_pressure="sp",
        specific_humidity_at_model_levels="q",
        temperature_at_model_levels="t",
        model_level_AB=AB_coefficients,
    )
    pipeline = specific_humidity_source | q_to_r_height

    input_fields = collect_fields_by_param(specific_humidity_source)
    output_fields = collect_fields_by_param(pipeline)

    # check for expected params
    assert set(input_fields) == {"2sh", "2t", "sp", "t", "q"}
    assert set(output_fields) == {"2sh", "2t", "sp", "2r"}

    # test unchanged fields agree
    for param in ("2sh", "2t", "sp"):
        for input_field, output_field in zip(input_fields[param], output_fields[param]):
            assert_fields_equal(input_field, output_field)

    # test pipeline output matches known good output
    result = output_fields["2r"][0].to_numpy()
    expected_relative_humidity = R2M_VALUES
    np.testing.assert_allclose(result, expected_relative_humidity)


def test_specific_humidity_to_relative_humidity_descending_model_levels(
    specific_humidity_source_descending_levels,
):
    # Regression test: the filter must sort the model levels itself, so the
    # result cannot depend on the order the model level fields arrive in.
    q_to_r_height = create_filter(
        "q_to_r_height",
        height=2,
        specific_humidity_at_height_level="2sh",
        relative_humidity_at_height_level="2r",
        temperature_at_height_level="2t",
        surface_pressure="sp",
        specific_humidity_at_model_levels="q",
        temperature_at_model_levels="t",
        model_level_AB=AB_coefficients,
    )
    pipeline = specific_humidity_source_descending_levels | q_to_r_height

    input_fields = collect_fields_by_param(specific_humidity_source_descending_levels)
    output_fields = collect_fields_by_param(pipeline)

    # check the model levels really are supplied in descending order
    assert [field.vertical.level() for field in input_fields["t"]] == sorted(T_VALUES, reverse=True)
    assert [field.vertical.level() for field in input_fields["q"]] == sorted(Q_VALUES, reverse=True)

    # check for expected params
    assert set(input_fields) == {"2sh", "2t", "sp", "t", "q"}
    assert set(output_fields) == {"2sh", "2t", "sp", "2r"}

    # test unchanged fields agree
    for param in ("2sh", "2t", "sp"):
        for input_field, output_field in zip(input_fields[param], output_fields[param]):
            assert_fields_equal(input_field, output_field)

    # test pipeline output matches known good output
    result = output_fields["2r"][0].to_numpy()
    expected_relative_humidity = R2M_VALUES
    np.testing.assert_allclose(result, expected_relative_humidity)


def test_height_level_specific_humidity_to_relative_humidity_round_trip(specific_humidity_source):
    q_to_r_height = create_filter(
        "q_to_r_height",
        height=2,
        specific_humidity_at_height_level="2sh",
        relative_humidity_at_height_level="2r",
        temperature_at_height_level="2t",
        surface_pressure="sp",
        specific_humidity_at_model_levels="q",
        temperature_at_model_levels="t",
        model_level_AB=AB_coefficients,
    )

    r_to_q_height = create_filter(
        "r_to_q_height",
        height=2,
        specific_humidity_at_height_level="2sh",
        relative_humidity_at_height_level="2r",
        temperature_at_height_level="2t",
        surface_pressure="sp",
        specific_humidity_at_model_levels="q",
        temperature_at_model_levels="t",
        model_level_AB=AB_coefficients,
    )

    relative_humidity_source = SelectAndAddFieldSource(
        specific_humidity_source | q_to_r_height,
        specific_humidity_source,
        params=["2r", "2t", "sp"],
        additional_params=["q", "t"],
    )

    pipeline = relative_humidity_source | r_to_q_height

    input_fields = collect_fields_by_param(specific_humidity_source)
    intermediate_fields = collect_fields_by_param(relative_humidity_source)
    output_fields = collect_fields_by_param(pipeline)

    # check for expected params
    assert set(input_fields) == {"2sh", "2t", "sp", "t", "q"}
    assert set(intermediate_fields) == {"2r", "2t", "sp", "t", "q"}
    assert set(output_fields) == {"2sh", "2r", "2t", "sp"}

    # test unchanged fields agree from beginning to end
    for param in ("2sh", "2t", "sp"):
        for input_field, output_field in zip(input_fields[param], output_fields[param]):
            assert_fields_equal(input_field, output_field)

    # test intermediate fields are unchanged
    for param in ("2r", "2t", "sp"):
        for intermediate_field, output_field in zip(intermediate_fields[param], output_fields[param]):
            assert_fields_equal(intermediate_field, output_field)


@skip_if_offline
def test_relative_humidity_to_specific_humidity_from_file(test_source):
    source = test_source("anemoi-transform/filters/input_single_level_specific_humidity_to_relative_humidity.grib")
    input_relative_humidity = test_source("anemoi-transform/filters/single_level_relative_humidity.npy").ds.to_numpy()

    template_field = source.ds.sel(**{"parameter.variable": "2d"})[0]

    new_field = Field.from_numpy(
        input_relative_humidity, template=template_field, **{"parameter.variable": "2r", "parameter.units": "%"}
    )
    source.ds = FieldList.from_fields(list(source.ds) + [new_field])

    r_to_q_height = create_filter(
        "r_to_q_height",
        height=2,
        specific_humidity_at_height_level="2q",
        relative_humidity_at_height_level="2r",
        temperature_at_height_level="2t",
        surface_pressure="sp",
        specific_humidity_at_model_levels="q",
        temperature_at_model_levels="t",
        model_level_AB=AB_coefficients_files,
    )

    pipeline = source | r_to_q_height

    input_fields = collect_fields_by_param(source)
    output_fields = collect_fields_by_param(pipeline)

    # check for expected params
    assert set(input_fields) == {"2sh", "2r", "2d", "2t", "sp", "t", "q"}
    assert set(output_fields) == {"2sh", "2r", "2d", "2t", "sp", "2q"}

    # test unchanged fields agree
    for param in ("2sh", "2r", "2d", "2t", "sp"):
        for input_field, output_field in zip(input_fields[param], output_fields[param]):
            assert_fields_equal(input_field, output_field)

    # test pipeline output matches known good output
    result = output_fields["2q"][0].to_numpy()
    expected_specific_humidity = output_fields["2sh"][0].to_numpy()
    np.testing.assert_allclose(result, expected_specific_humidity)


def test_relative_humidity_to_specific_humidity(relative_humidity_source):
    r_to_q_height = create_filter(
        "r_to_q_height",
        height=2,
        specific_humidity_at_height_level="2sh",
        relative_humidity_at_height_level="2r",
        temperature_at_height_level="2t",
        surface_pressure="sp",
        specific_humidity_at_model_levels="q",
        temperature_at_model_levels="t",
        model_level_AB=AB_coefficients,
    )
    pipeline = relative_humidity_source | r_to_q_height

    input_fields = collect_fields_by_param(relative_humidity_source)
    output_fields = collect_fields_by_param(pipeline)

    # check for expected params
    assert set(input_fields) == {"2r", "2t", "sp", "t", "q"}
    assert set(output_fields) == {"2r", "2t", "sp", "2sh"}

    # test unchanged fields agree
    for param in ("2r", "2t", "sp"):
        for input_field, output_field in zip(input_fields[param], output_fields[param]):
            assert_fields_equal(input_field, output_field)

    # test pipeline output matches known good output
    result = output_fields["2sh"][0].to_numpy()
    expected_specific_humidity = Q2M_VALUES
    np.testing.assert_allclose(result, expected_specific_humidity)


def test_height_level_relative_humidity_to_specific_humidity_round_trip(relative_humidity_source):
    r_to_q_height = create_filter(
        "r_to_q_height",
        height=2,
        specific_humidity_at_height_level="2sh",
        relative_humidity_at_height_level="2r",
        temperature_at_height_level="2t",
        surface_pressure="sp",
        specific_humidity_at_model_levels="q",
        temperature_at_model_levels="t",
        model_level_AB=AB_coefficients,
    )

    q_to_r_height = create_filter(
        "q_to_r_height",
        height=2,
        specific_humidity_at_height_level="2sh",
        relative_humidity_at_height_level="2r",
        temperature_at_height_level="2t",
        surface_pressure="sp",
        specific_humidity_at_model_levels="q",
        temperature_at_model_levels="t",
        model_level_AB=AB_coefficients,
    )

    specific_humidity_source = SelectAndAddFieldSource(
        relative_humidity_source | r_to_q_height,
        relative_humidity_source,
        params=["2sh", "2t", "sp"],
        additional_params=["q", "t"],
    )

    pipeline = specific_humidity_source | q_to_r_height

    input_fields = collect_fields_by_param(relative_humidity_source)
    intermediate_fields = collect_fields_by_param(specific_humidity_source)
    output_fields = collect_fields_by_param(pipeline)

    # check for expected params
    assert set(input_fields) == {"2r", "2t", "sp", "t", "q"}
    assert set(intermediate_fields) == {"2sh", "2t", "sp", "t", "q"}
    assert set(output_fields) == {"2sh", "2r", "2t", "sp"}

    # test unchanged fields agree from beginning to end
    for param in ("2r", "2t", "sp"):
        for input_field, output_field in zip(input_fields[param], output_fields[param]):
            assert_fields_equal(input_field, output_field)

    # test intermediate fields are unchanged
    for param in ("2sh", "2t", "sp"):
        for intermediate_field, output_field in zip(intermediate_fields[param], output_fields[param]):
            assert_fields_equal(intermediate_field, output_field)


@skip_if_offline
def test_specific_humidity_to_dewpoint_from_file(test_source):
    source = test_source("anemoi-transform/filters/input_single_level_specific_humidity_to_relative_humidity.grib")

    q_to_d_height = create_filter(
        "q_to_d_height",
        height=2,
        specific_humidity_at_height_level="2sh",
        dewpoint_temperature_at_height_level="2td",
        surface_pressure="sp",
        specific_humidity_at_model_levels="q",
        temperature_at_model_levels="t",
        model_level_AB=AB_coefficients_files,
    )

    pipeline = source | q_to_d_height

    input_fields = collect_fields_by_param(source)
    output_fields = collect_fields_by_param(pipeline)

    # check for expected params
    assert set(input_fields) == {"2sh", "2d", "2t", "sp", "t", "q"}
    assert set(output_fields) == {"2sh", "2d", "2t", "sp", "2td"}

    # test unchanged fields agree
    for param in ("2sh", "2d", "2t", "sp"):
        for input_field, output_field in zip(input_fields[param], output_fields[param]):
            assert_fields_equal(input_field, output_field)

    # test pipeline output matches known good output
    result = output_fields["2td"][0].to_numpy()
    expected_dewpoint_temperature = test_source(
        "anemoi-transform/filters/single_level_dewpoint_temperature.npy"
    ).ds.to_numpy()
    np.testing.assert_allclose(result, expected_dewpoint_temperature)


def test_specific_humidity_to_dewpoint_temperature(specific_humidity_source):
    q_to_d_height = create_filter(
        "q_to_d_height",
        height=2,
        specific_humidity_at_height_level="2sh",
        dewpoint_temperature_at_height_level="2d",
        surface_pressure="sp",
        specific_humidity_at_model_levels="q",
        temperature_at_model_levels="t",
        model_level_AB=AB_coefficients,
    )
    pipeline = specific_humidity_source | q_to_d_height

    input_fields = collect_fields_by_param(specific_humidity_source)
    output_fields = collect_fields_by_param(pipeline)

    # check for expected params
    assert set(input_fields) == {"2sh", "2t", "sp", "t", "q"}
    assert set(output_fields) == {"2sh", "2t", "sp", "2d"}

    # test unchanged fields agree
    for param in ("2sh", "2t", "sp"):
        for input_field, output_field in zip(input_fields[param], output_fields[param]):
            assert_fields_equal(input_field, output_field)

    # test pipeline output matches known good output
    result = output_fields["2d"][0].to_numpy()
    expected_relative_humidity = D2M_VALUES
    np.testing.assert_allclose(result, expected_relative_humidity)


def test_height_level_specific_humidity_to_dewpoint_temperature_round_trip(specific_humidity_source):
    q_to_d_height = create_filter(
        "q_to_d_height",
        height=2,
        specific_humidity_at_height_level="2sh",
        dewpoint_temperature_at_height_level="2d",
        surface_pressure="sp",
        specific_humidity_at_model_levels="q",
        temperature_at_model_levels="t",
        model_level_AB=AB_coefficients,
    )

    d_to_q_height = create_filter(
        "d_to_q_height",
        height=2,
        specific_humidity_at_height_level="2sh",
        dewpoint_temperature_at_height_level="2d",
        surface_pressure="sp",
        specific_humidity_at_model_levels="q",
        temperature_at_model_levels="t",
        model_level_AB=AB_coefficients,
    )

    dewpoint_temperature_source = SelectAndAddFieldSource(
        specific_humidity_source | q_to_d_height,
        specific_humidity_source,
        params=["2d", "sp"],
        additional_params=["2t", "q", "t"],
    )

    pipeline = dewpoint_temperature_source | d_to_q_height

    input_fields = collect_fields_by_param(specific_humidity_source)
    intermediate_fields = collect_fields_by_param(dewpoint_temperature_source)
    output_fields = collect_fields_by_param(pipeline)

    # check for expected params
    assert set(input_fields) == {"2sh", "2t", "sp", "t", "q"}
    assert set(intermediate_fields) == {"2d", "2t", "sp", "t", "q"}
    assert set(output_fields) == {"2sh", "2t", "2d", "sp"}

    # test unchanged fields agree from beginning to end
    for param in ("2sh", "2t", "sp"):
        for input_field, output_field in zip(input_fields[param], output_fields[param]):
            assert_fields_equal(input_field, output_field)

    # test intermediate fields are unchanged
    for param in ("2d", "2t", "sp"):
        for intermediate_field, output_field in zip(intermediate_fields[param], output_fields[param]):
            assert_fields_equal(intermediate_field, output_field)


@skip_if_offline
def test_dewpoint_to_specific_humidity_from_file(test_source):
    source = test_source("anemoi-transform/filters/input_single_level_specific_humidity_to_relative_humidity.grib")
    input_dewpoint_temperature = test_source(
        "anemoi-transform/filters/single_level_dewpoint_temperature.npy"
    ).ds.to_numpy()
    template_field = source.ds.sel(**{"parameter.variable": "2d"})[0]
    ds = source.ds.sel(**{"parameter.variable": ["2sh", "2t", "sp", "q", "t"]})

    new_field = Field.from_numpy(input_dewpoint_temperature, template=template_field, param="2d")
    ds = FieldList.from_fields(list(ds) + [new_field])
    source.ds = ds

    d_to_q_height = create_filter(
        "d_to_q_height",
        height=2,
        specific_humidity_at_height_level="2q",
        dewpoint_temperature_at_height_level="2d",
        surface_pressure="sp",
        specific_humidity_at_model_levels="q",
        temperature_at_model_levels="t",
        model_level_AB=AB_coefficients_files,
    )

    pipeline = source | d_to_q_height

    input_fields = collect_fields_by_param(source)
    output_fields = collect_fields_by_param(pipeline)

    # check for expected params
    assert set(input_fields) == {"2sh", "2d", "2t", "sp", "t", "q"}
    assert set(output_fields) == {"2sh", "2d", "2t", "sp", "2q"}

    # test unchanged fields agree
    for param in ("2sh", "2d", "2t", "sp"):
        for input_field, output_field in zip(input_fields[param], output_fields[param]):
            assert_fields_equal(input_field, output_field)

    # test pipeline output matches known good output
    result = output_fields["2q"][0].to_numpy()
    expected_specific_humidity = output_fields["2sh"][0].to_numpy()
    np.testing.assert_allclose(result, expected_specific_humidity)


def test_dewpoint_temperature_to_specific_humidity(dewpoint_temperature_source):
    d_to_q_height = create_filter(
        "d_to_q_height",
        height=2,
        specific_humidity_at_height_level="2sh",
        dewpoint_temperature_at_height_level="2d",
        surface_pressure="sp",
        specific_humidity_at_model_levels="q",
        temperature_at_model_levels="t",
        model_level_AB=AB_coefficients,
    )
    pipeline = dewpoint_temperature_source | d_to_q_height

    input_fields = collect_fields_by_param(dewpoint_temperature_source)
    output_fields = collect_fields_by_param(pipeline)

    # check for expected params
    assert set(input_fields) == {"2d", "sp", "t", "q"}
    assert set(output_fields) == {"2d", "sp", "2sh"}

    # test unchanged fields agree
    for param in ("2d", "sp"):
        for input_field, output_field in zip(input_fields[param], output_fields[param]):
            assert_fields_equal(input_field, output_field)

    # test pipeline output matches known good output
    result = output_fields["2sh"][0].to_numpy()
    expected_specific_humidity = Q2M_VALUES
    np.testing.assert_allclose(result, expected_specific_humidity, atol=1e-7)


def test_height_level_dewpoint_temperature_to_specific_humidity_round_trip(dewpoint_temperature_source):
    d_to_q_height = create_filter(
        "d_to_q_height",
        height=2,
        specific_humidity_at_height_level="2sh",
        dewpoint_temperature_at_height_level="2d",
        surface_pressure="sp",
        specific_humidity_at_model_levels="q",
        temperature_at_model_levels="t",
        model_level_AB=AB_coefficients,
    )

    q_to_d_height = create_filter(
        "q_to_d_height",
        height=2,
        specific_humidity_at_height_level="2sh",
        dewpoint_temperature_at_height_level="2d",
        surface_pressure="sp",
        specific_humidity_at_model_levels="q",
        temperature_at_model_levels="t",
        model_level_AB=AB_coefficients,
    )

    specific_humidity_source = SelectAndAddFieldSource(
        dewpoint_temperature_source | d_to_q_height,
        dewpoint_temperature_source,
        params=["2sh", "sp"],
        additional_params=["q", "t"],
    )

    pipeline = specific_humidity_source | q_to_d_height

    input_fields = collect_fields_by_param(dewpoint_temperature_source)
    intermediate_fields = collect_fields_by_param(specific_humidity_source)
    output_fields = collect_fields_by_param(pipeline)

    # check for expected params
    assert set(input_fields) == {"2d", "sp", "t", "q"}
    assert set(intermediate_fields) == {"2sh", "sp", "t", "q"}
    assert set(output_fields) == {"2sh", "2d", "sp"}

    # test unchanged fields agree from beginning to end
    for param in ("2d", "sp"):
        for input_field, output_field in zip(input_fields[param], output_fields[param]):
            assert_fields_equal(input_field, output_field)

    # test intermediate fields are unchanged
    for param in ("2sh", "sp"):
        for intermediate_field, output_field in zip(intermediate_fields[param], output_fields[param]):
            assert_fields_equal(intermediate_field, output_field)


if __name__ == "__main__":
    """Run all test functions that start with 'test_'."""
    for name, obj in list(globals().items()):
        if name.startswith("test_") and callable(obj):
            print(f"Running {name}...")
            obj()
