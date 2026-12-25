from collections.abc import Collection, Sequence
from typing import Any


def _acted(peal: Collection[Any], domain: Sequence[Any]) -> list[Any]:
    """Each permutation of `peal` applied to `domain`.

    A domain of another length than the permutations reached sympy, which
    refused it with a ``TypeError`` from inside the call.
    """
    for permutation in peal:
        if len(domain) != permutation.size:
            raise ValueError(
                f"the domain has {len(domain)} elements and the peal "
                f"permutes {permutation.size}; give one for each bell")
    return [permutation(domain) for permutation in peal]


class GenericPeal:
    """A collection of named peals that can be acted on a domain.

    The base for the *named-peal* model: `peals` maps a name to a list of
    permutations, and `act` applies one of them by name. :class:`Peals`
    works that way and inherits this.

    :class:`music.PlainChanges` deliberately does not. It is built from one
    peal rather than holding several, so its `act` acts that peal and takes
    the domain first -- ``act(domain)`` rather than ``act(name, domain)``.
    The two are different operations that happen to share a verb.

    Attributes
    ----------
    nelements : int
        The number of elements in the domain.
    peals : dict
        A dictionary containing the peals and their
        corresponding actions.
    acted_peals : dict
        A dictionary containing the acted peals and their
        results.
    domain : list
        The domain on which the peals are acted.

    Methods
    -------
    act
        Acts a specific peal on the specified domain.
    act_all
        Acts all peals on the specified domain.


    See Also
    --------
    Peals : the peals Tintinnalogia names, built on this.

    Examples
    --------
    >>> peal = GenericPeal()
    >>> peal.peals = {"rows": PlainChanges(4).peal_direct[:4]}
    >>> rows = peal.act("rows", domain=[220, 275, 330, 440])
    >>> len(rows), len(rows[0])
    (4, 4)

    `nelements` is what a default domain would be built from, so a bare
    `GenericPeal` needs the domain passed:

    >>> peal.act("rows")               # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    ValueError: nelements has not been set, ...
    """

    #: name -> list of permutations. Empty rather than None: a collection
    #: with nothing in it is what an unpopulated one is, and act() refuses
    #: to run on either.
    peals: dict
    acted_peals: dict

    def __init__(self) -> None:
        """Initializes a GenericPeal object."""
        self.nelements: int | None = None
        self.peals = {}
        self.acted_peals = {}
        self.domain: Sequence[Any] | None = None

    def act(self, peal: str, domain: Sequence[Any] | None = None
            ) -> list[Any]:
        """Acts a specific peal on the specified domain.

        Parameters
        ----------
        peal : str
            The name of the peal to act.
        domain : list, optional
            The domain on which to act the peal.
            Defaults to None.

        Returns
        -------
        list
            The result of acting the peal on the specified domain.

        Raises
        ------
        ValueError
            If no peals are defined, no domain is given and `nelements`
            is not set, or the domain's length is not the number of
            elements the peal permutes.
        KeyError
            If no peal goes by `peal`.

        """
        if not self.peals:
            raise ValueError(
                "no peals have been defined on this object yet"
            )
        if peal not in self.peals:
            raise KeyError(
                f"no peal named {peal!r}; defined: {sorted(self.peals)}"
            )
        if domain is None:
            if self.nelements is None:
                raise ValueError(
                    "nelements has not been set, so no default domain can "
                    "be built; pass domain explicitly"
                )
            domain = list(range(self.nelements))
        return _acted(self.peals[peal], domain)

    def act_all(self, domain: Sequence[Any] | None = None) -> None:
        """Acts all peals on the specified domain.

        Parameters
        ----------
        domain : list, optional
            The domain on which to act the peals.
            Defaults to None.

        Raises
        ------
        ValueError
            As :meth:`act` raises it.

        """
        if not self.peals:
            raise ValueError(
                "no peals have been defined on this object yet"
            )
        if domain is None:
            if self.nelements is None:
                raise ValueError(
                    "nelements has not been set, so no default domain can "
                    "be built; pass domain explicitly"
                )
            domain = list(range(self.nelements))
        acted_peals = {}
        for peal in self.peals:
            acted_peals[peal + "_acted"] = _acted(self.peals[peal], domain)
        self.domain = domain
        self.acted_peals = acted_peals
