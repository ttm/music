"""How much of the article the test suite actually checks.

`RECONCILIATION.md` compares the package with the MASS reference
implementation. `tests/test_article.py` compares it with the article the
reference accompanies. This measures the second: it reads the labelled
equations out of the article's LaTeX source, finds which of them a test
names, and reports the rest.

    python tools/article_coverage.py                 # the report
    python tools/article_coverage.py --mass PATH     # against a checkout
    python tools/article_coverage.py --strict        # the release gate

Strict mode requires every article source and a citation for every
implemented equation that a test could settle.

An equation counts as checked when a test cites its label, so the number
below is only as honest as the citations are. It is a measure of what has
been looked at, not a proof that the looking was thorough.

The article writes about half its labels with a prefix, ``eq:lut``, and the
rest without one, ``vbrF``. Both are cited with it, ``eq:vbrF``, because a
bare ``square`` would count every mention of a square as a citation.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.mass_reference import ReferenceNotFound, locate  # noqa: E402

TESTS = Path(__file__).resolve().parent.parent / 'tests'

#: Why an equation is not checked, where the reason is not "nobody has yet".
#: `100 %` is not the target: some of what the article states is about
#: things this package does not implement, and a test for those would be a
#: test of nothing. Anything absent from this map and uncited is simply
#: outstanding work.
UNIMPLEMENTED: dict[str, str] = {
    'escSim': 'the five symmetric scales, chromatic, whole tones, minor '
              'thirds, major thirds and tritones: `music.scale` has none of '
              'them by name. The legacy `Being` keeps all but the first as '
              'frequencies, which `tests/test_legacy_audit.py` checks',
}

#: Statements the article makes that no test could settle as written.
NOT_A_CHECK = {
    'vinculos': 'a schema rather than a formula: it says a vibrato rate may '
                'be a function of the note frequency, without fixing which. '
                '`music.bonds` is where such a function goes, and '
                '`tests/test_bonds.py` checks that place rather than a '
                'formula the article does not give',
}
#: The article's own sources, in the order a reader meets them.
SOURCES = ('body.tex', 'spectra.tex', 'notesInMusic.tex')

#: What equations() reads of a source: a section's title, where an equation
#: begins and ends, and a label. A label outside an equation is a section's
#: or a figure's, unless it has the prefix: the table of intervals does.
_TOKENS = re.compile(r'\\(?:sub)*section\*?\{(?P<section>[^}]*)\}'
                     r'|\\(?P<edge>begin|end)\{(?:equation|align)\*?\}'
                     r'|\\label\{(?P<label>[^}]*)\}')


def equations(doc: Path) -> OrderedDict:
    """Every labelled equation in the sources, with the section it sits in."""
    found: OrderedDict = OrderedDict()
    for name in SOURCES:
        path = doc / name
        if not path.is_file():
            continue
        text = re.sub(r'(?<!\\)%.*', '', path.read_text())
        section, inside = '', False
        for match in _TOKENS.finditer(text):
            label = match['label']
            if match['section'] is not None:
                section = match['section']
            elif match['edge']:
                inside = match['edge'] == 'begin'
            elif inside or label.startswith('eq:'):
                found[label.removeprefix('eq:')] = (name, section)
    return found


def cited() -> set:
    """The equation labels the test suite names."""
    names = set()
    for path in TESTS.glob('test_*.py'):
        names |= set(re.findall(r'eq:([A-Za-z0-9_-]+)', path.read_text()))
    return names


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mass', help='path to a MASS checkout')
    parser.add_argument('--strict', action='store_true',
                        help='fail on missing sources or uncited equations')
    args = parser.parse_args(argv)

    try:
        doc = locate(args.mass).parent.parent.parent / 'doc'
    except ReferenceNotFound as error:
        print(error)
        return 1
    missing = [name for name in SOURCES if not (doc / name).is_file()]
    if args.strict and missing:
        print(f'missing article sources under {doc}: {", ".join(missing)}')
        return 1
    found = equations(doc)
    if not found:
        print(f'no article sources under {doc}')
        return 1
    # A test may discuss an equation no test could settle -- test_bonds.py
    # names eq:vinculos to say what it is checking instead of it -- so a
    # mention is not a citation for those.
    checked = cited() - set(NOT_A_CHECK)

    by_source: OrderedDict = OrderedDict()
    for label, (source, section) in found.items():
        by_source.setdefault(source, []).append((label, section))

    for source, entries in by_source.items():
        hits = sum(1 for label, _ in entries if label in checked)
        print(f'\n{source}: {hits} of {len(entries)} equations checked')
        for label, section in entries:
            if label in checked:
                mark, note = 'x', ''
            elif label in UNIMPLEMENTED:
                mark, note = '-', f'  -- {UNIMPLEMENTED[label]}'
            elif label in NOT_A_CHECK:
                mark, note = '.', f'  -- {NOT_A_CHECK[label]}'
            else:
                mark, note = ' ', ''
            print(f'  [{mark}] eq:{label:<21} {section}{note}')

    total = len(found)
    total_hits = sum(1 for label in found if label in checked)
    absent = sum(1 for label in found if label in UNIMPLEMENTED)
    unsettleable = sum(1 for label in found if label in NOT_A_CHECK)
    reachable = total - absent - unsettleable
    reachable_percent = (f'{100 * total_hits / reachable:.0f} %'
                         if reachable else 'n/a')

    print(f'\n  [x] checked                     {total_hits}')
    print(f'  [ ] implemented, not yet checked '
          f'{reachable - total_hits}')
    print(f'  [-] not implemented here         {absent}')
    print(f'  [.] not settleable by a test     {unsettleable}')
    print(f'\n{total_hits} of {total} labelled equations are cited by a test '
          f'({100 * total_hits / total:.0f} %); {total_hits} of {reachable} '
          f'of the ones a test could settle '
          f'({reachable_percent})')

    for label in sorted(UNIMPLEMENTED):
        if label in checked:
            print(f'\neq:{label} is listed as not implemented here but a '
                  f'test cites it; move it out of the map')
            return 1

    stray = checked - set(found)
    if stray:
        print(f'\ncited by a test but not in the article: '
              f'{sorted("eq:" + s for s in stray)}')
        return 1
    uncited = set(found) - checked - set(NOT_A_CHECK) - set(UNIMPLEMENTED)
    if args.strict and uncited:
        print('\nimplemented equations without a test citation: '
              + ', '.join(f'eq:{label}' for label in sorted(uncited)))
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
