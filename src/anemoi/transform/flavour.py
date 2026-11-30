# (C) Copyright 2025-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging
from collections import defaultdict
from typing import Any

from anemoi.utils.rules import Rule
from anemoi.utils.rules import RuleSet

from anemoi.transform import Field
from anemoi.transform import FieldList
from anemoi.transform.fields import MISSING_METADATA
from anemoi.transform.fields import Flavour
from anemoi.transform.metadata import get_metadata
from anemoi.transform.metadata import key_to_component

LOG = logging.getLogger(__name__)

# Labels set on the fields whose level or level type a flavour set. The level
# or level type a flavour sets can be the field's own GRIB one (e.g.
# ``levelist: 2`` on a 2 m temperature): the field alone does not tell them
# from the ones decoded from GRIB (see the ``mars`` retrieval system).
FLAVOUR_LEVEL_LABEL = "labels.anemoi_flavour_level"
FLAVOUR_LEVTYPE_LABEL = "labels.anemoi_flavour_levtype"
_FLAVOUR_LABELS = {"vertical.level": FLAVOUR_LEVEL_LABEL, "vertical.level_type": FLAVOUR_LEVTYPE_LABEL}


class _FieldMetadataMapping:
    """A Mapping-like wrapper around a field, for use with Rule.match().

    Rule.match() expects a Mapping, using ``key in obj`` and ``obj[key]``.
    earthkit-data fields support neither, and earthkit-data 1.0 removed the
    no-argument ``field.metadata()`` call that used to return a dict-like object,
    so the field has to be adapted.

    Keys are resolved with :func:`anemoi.transform.metadata.get_metadata`, so
    flavour rules can be written against raw metadata keys (e.g. GRIB keys such as
    ``paramId``) as well as MARS-style keys (e.g. ``param``, ``levtype``).
    """

    _MISSING = object()

    def __init__(self, field: Field, unresolved: set[str]) -> None:
        self._field = field
        self._unresolved = unresolved

    def __contains__(self, key: str) -> bool:
        if get_metadata(self._field, key, default=self._MISSING) is not self._MISSING:
            return True
        if key not in self._unresolved:
            self._unresolved.add(key)
            LOG.warning(
                "Flavour rule key '%s' cannot be resolved on field %s, rules using it will not match. "
                "Raw GRIB keys are lost once a field is modified, prefer keys such as 'param' or 'levtype'.",
                key,
                self._field,
            )
        return False

    def __getitem__(self, key: str) -> Any:
        return get_metadata(self._field, key)


class RuleBasedFlavour(Flavour):
    """Rule-based flavour for GRIB files."""

    def __init__(self, rules: RuleSet | list[Rule] | dict[str, Any]):
        """Initialize the RuleBasedFlavour with a set of rules.

        Parameters
        ----------
        rules : Union[RuleSet, List[Rule], Dict[str, Any]]
            The rules to be applied, which can be a RuleSet, a list of Rule objects,
            or a dictionary mapping keys to rule definitions.
        """
        rules = RuleSet.from_any(rules)
        per_target = defaultdict(list)
        for rule in rules:
            result = rule.result
            assert isinstance(result, dict), "Expected a dictionary as result."
            for key, value in result.items():
                per_target[key].append(Rule(rule.condition, value))

        self.rules = {}
        for key, value in per_target.items():
            self.rules[key] = RuleSet.from_any(value)

        self._unresolved_keys: set[str] = set()

    def apply(self, field: Field) -> Field:
        """Apply the flavour to a single field.

        Parameters
        ----------
        field : Field
            The field to which the flavour will be applied.

        Returns
        -------
        Field
            The field with the applied flavour, labelled with
            :data:`FLAVOUR_LEVEL_LABEL` / :data:`FLAVOUR_LEVTYPE_LABEL` when
            the flavour set its level / level type.
        """
        flavoured = Field.flavoured(field, self)
        labels = {}
        for key in self.keys():
            label = _FLAVOUR_LABELS.get(key_to_component(key))
            if label is not None and self(key, field) is not MISSING_METADATA:
                labels[label] = True
        return flavoured.set(**labels) if labels else flavoured

    def map(self, fieldlist: FieldList) -> FieldList:
        """Apply the flavour to a fieldlist.

        Parameters
        ----------
        fieldlist : FieldList
            The list of fields to which the flavour will be applied.

        Returns
        -------
        FieldList
            The list of fields with the applied flavour.
        """
        return FieldList.from_fields([self.apply(field) for field in fieldlist])

    def keys(self) -> Any:
        """The metadata keys this flavour may override.

        Returns
        -------
        Any
            The keys targeted by the flavour rules.
        """
        return self.rules.keys()

    def __call__(self, key: str, field: Field) -> Any:
        """Called when the field metadata is queried.

        Parameters
        ----------
        key : str
            The metadata key being queried.
        field : Field
            The field whose metadata is being queried.

        Returns
        -------
        Any
            The result of the metadata query, or MISSING_METADATA if no match is found.
        """
        if key not in self.rules:
            return MISSING_METADATA

        for rule in self.rules[key]:
            if rule.match(_FieldMetadataMapping(field, self._unresolved_keys)):
                return rule.result

        return MISSING_METADATA
