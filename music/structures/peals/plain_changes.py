"""
Present plain changes as swaps and act in domains to make peals.

References
----------
.. [1] Duckworth, Richard, and Fabian Stedman. *Tintinnalogia, or, The
       Art of Ringing*, 1668.
       https://www.gutenberg.org/files/18567/18567-h/18567-h.htm
"""

from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING, Any

from ..._warn import warn
from .._sympy import combinatorics
from .base import _acted

if TYPE_CHECKING:
    from sympy.combinatorics import Permutation


class PlainChanges:
    """
    Presents plain changes as swaps and acts in domains to make peals.

    See Also
    --------
    Peals : the shorter peals Tintinnalogia names.
    bell_tuning : frequencies for the bells to ring at.
    InterestingPermutations : rotations, mirrors and the other groups.

    Examples
    --------
    >>> peal = PlainChanges(4)
    >>> len(peal.peal_direct)          # every permutation of four bells, once
    24
    >>> rows = peal.act([220, 275, 330, 440])
    >>> len(rows), len(rows[0])
    (24, 4)
    >>> notes = [adsr(sonic_vector=note(freq, duration=0.15))
    ...          for row in rows for freq in row]  # shaped: quiet joins
    >>> write_wav_mono(horizontal_stack(*notes), "peal.wav")
    """

    # Filled by perform_peal, which __init__ always calls.
    peal_direct: list
    peal_sequence: list
    peals: dict

    def __init__(self, nelements: int = 4, nhunts: int | None = None,
                 hunts: Any = None) -> None:
        """
        Initializes a PlainChanges object.

        Parameters
        ----------
        nelements : int, optional
            The number of elements. Defaults to 4.
        nhunts : int, optional
            The number of hunts. Defaults to
            :meth:`saturating_hunts`, which rings every row once.
        hunts : dict, optional
            Not read, and passing it warns. It is meant for hunts that
            start somewhere other than the lead, and the layout is always
            the one `nhunts` gives.

        Raises
        ------
        ValueError
            If there are fewer than two elements, or the number of hunts
            is negative or not fewer than the elements.

        """
        if hunts is not None:
            warn("PlainChanges does not read hunts; the hunts are laid "
                 "out by nhunts")
        self.domain: Sequence[Any] | None = None
        self.acted_peals: dict[str, list[Any]] | None = None
        hunts = self.initialize_hunts(nelements, nhunts)
        Permutation = combinatorics().Permutation
        self.nelements = nelements
        self.neutral_perm = Permutation(size=nelements)
        self.neighbor_swaps = [Permutation(i, i + 1, size=nelements)
                               for i in range(nelements - 1)]
        self.domains: list[Any] = []
        self.perform_peal(nelements, dict(hunts))
        self.hunts = hunts

    @staticmethod
    def saturating_hunts(nelements: int) -> int:
        """
        Number of hunts that yields a peal over the whole symmetric group.

        For ``nelements`` bells this is ``nelements - 3``, floored at one.
        Below it the peal is a proper subset of the permutations: with two
        hunts, ``PlainChanges(6, 2)`` rings 120 of the 720 rows and
        ``PlainChanges(8, 2)`` 224 of 40320. Above it nothing is gained,
        which is what the warning in initialize_hunts reports.

        Parameters
        ----------
        nelements : int
            The number of elements.

        Returns
        -------
        int
            The saturating number of hunts.

        """
        return max(1, nelements - 3)

    def initialize_hunts(self, nelements: int = 4,
                         nhunts: int | None = None
                         ) -> dict[str, dict[str, Any]]:
        """
        Initializes the hunts dictionary.

        Parameters
        ----------
        nelements : int, optional
            The number of elements. Defaults to 4.
        nhunts : int, optional
            The number of hunts. Defaults to the
            value of saturating_hunts(nelements), which is the number
            that makes the peal traverse every permutation exactly once.
            Pass a smaller value deliberately for a shorter peal.

        Returns
        -------
        dict
            The hunts dictionary.

        Raises
        ------
        ValueError
            If there are fewer than two elements, or the number of hunts
            is negative or not fewer than the elements. A change swaps two
            bells, so one bell has none, and as many hunts as bells leave
            the last hunt no bell to pass.

        """
        if nelements < 2:
            raise ValueError(
                f"nelements must be at least 2; got {nelements}. A change "
                "swaps two bells")
        saturating = self.saturating_hunts(nelements)
        if not nhunts:
            nhunts = saturating
        if nhunts < 0:
            raise ValueError(f"nhunts cannot be negative; got {nhunts}")
        if nhunts >= nelements:
            raise ValueError(
                f"there must be fewer hunts than elements; got {nhunts} "
                f"for {nelements}. The last hunt needs a bell to pass")
        elif nhunts > saturating:
            warn(
                f"{nhunts} hunts ring the same peal as {saturating}, the "
                f"most that change anything on {nelements} bells")
        hunts_dict = {}
        for hunt in range(nhunts):
            if hunt == nhunts - 1:
                next_ = None
            else:
                next_ = "hunt" + str(hunt + 1)
            hunts_dict["hunt" + str(hunt)] = dict(level=hunt, position=hunt,
                                                  status="started",
                                                  direction="up", next_=next_)
        return hunts_dict

    def perform_peal(self, nelements: int,
                     hunts: dict[str, dict[str, Any]] | None = None
                     ) -> dict[str, dict[str, Any]]:
        """
        Performs a peal.

        Parameters
        ----------
        nelements : int
            The number of elements.
        hunts : dict, optional
            The hunts dictionary. Defaults to None.

        Returns
        -------
        dict
            The updated hunts dictionary.

        Raises
        ------
        ValueError
            As :meth:`perform_change` raises it, or :meth:`initialize_hunts`
            for fewer than two elements.

        """
        if hunts is None:
            hunts = self.initialize_hunts(nelements)
        permutation, hunts = self.perform_change(nelements, hunts)
        total_perm = permutation
        peal_direct = [self.neutral_perm]
        peal_sequence = [permutation]
        while total_perm != self.neutral_perm:
            peal_direct += [total_perm]
            permutation, hunts = self.perform_change(nelements, hunts)
            total_perm = permutation * total_perm
            peal_sequence += [permutation]
        self.peal_direct = peal_direct
        self.peal_sequence = peal_sequence
        # act_all() iterates this mapping; it was left as None, so the
        # method could never run on a PlainChanges.
        self.peals = {"peal_direct": peal_direct,
                      "peal_sequence": peal_sequence}
        return hunts

    def perform_change(self, nelements: int, hunts: dict[str, dict[str, Any]],
                       hunt: str | None = None
                       ) -> tuple["Permutation", dict[str, dict[str, Any]]]:
        """
        Performs a change procedure.

        Parameters
        ----------
        nelements : int
            The number of elements.
        hunts : dict
            The hunts dictionary.
        hunt : str, optional
            The current hunt. Defaults to None.

        Returns
        -------
        Permutation
            The permutation of the change.
        dict
            The updated hunts dictionary.

        Raises
        ------
        ValueError
            If `nelements` is more than this object was built for, whose
            swaps it changes with, or `hunts` holds no `hunt`.

        """
        if nelements > self.nelements:
            raise ValueError(
                f"this PlainChanges was built for {self.nelements} bells "
                f"and has no swaps for {nelements}; build one for "
                f"{nelements}")
        if hunt is None:
            hunt = "hunt0"
        if hunt not in hunts:
            raise ValueError(
                f"hunts holds no {hunt!r}; give the hunts initialize_hunts "
                f"lays out")
        hunt_ = hunts[hunt]
        direction = hunt_["direction"]
        assert direction in {"up", "down"}
        position = hunt_["position"]
        swap_with = (position - 1, position + 1)[direction == "up"]
        cut_bellow = sum([hunts["hunt" + str(i)]["direction"] == "up"
                          for i in range(hunt_["level"])])
        cut_above = nelements - (hunt_["level"] - cut_bellow)
        domain = list(range(nelements))[cut_bellow:cut_above]
        self.domains += [(domain, cut_bellow, cut_above, hunt_["level"], hunt,
                          position, swap_with)]
        if swap_with in domain:
            swap = self.neighbor_swaps[(position - 1, position)
                                       [direction == "up"]]
            for ahunt in hunts:
                if hunts[ahunt]["position"] == swap_with:
                    hunts[ahunt]["position"] = position
            hunts[hunt]["position"] = swap_with
        else:
            new_direction = ("up", "down")[direction == "up"]
            hunts[hunt]["direction"] = new_direction
            self.domains += ["invert", new_direction, hunt]
            if hunt_["next_"] is None:
                swap = self.neighbor_swaps[(domain[0], domain[-2])
                                           [new_direction == "up"]]
            else:
                subsequent_hunt = hunt_["next_"]
                swap, hunts = self.perform_change(nelements, hunts,
                                                  subsequent_hunt)
        self.domains += [swap]
        return swap, hunts

    def act(self, domain: Sequence[Any] | None = None,
            peal: Collection["Permutation"] | None = None) -> list[Any]:
        """
        Acts in a domain using a peal.

        Parameters
        ----------
        domain : list, optional
            The domain. Defaults to None.
        peal : list, optional
            The peal. Defaults to None.

        Returns
        -------
        list
            The acted domain.

        Raises
        ------
        ValueError
            If the domain's length is not the number of elements the peal
            permutes.

        """
        if domain is None:
            domain = list(range(self.nelements))
        if peal is None:
            peal = self.peal_direct
        return _acted(peal, domain)

    def act_all(self, domain: Sequence[Any] | None = None) -> None:
        """
        Acts in all peals using a domain.

        Parameters
        ----------
        domain : list, optional
            The domain. Defaults to None.

        Raises
        ------
        ValueError
            As :meth:`act` raises it.

        """
        if domain is None:
            domain = list(range(self.nelements))
        acted_peals = {}
        for peal in self.peals:
            acted_peals[peal + "_acted"] = _acted(self.peals[peal], domain)
        self.domain = domain
        self.acted_peals = acted_peals
