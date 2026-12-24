#!/usr/bin/env python3
"""Check that every subject in ``.zenodo.json`` is the term it says it is.

The archival subjects are controlled-vocabulary terms rather than free
keywords: each carries a scheme, a label and an identifier, and the point of
them is that a machine can follow the identifier. Nothing checked that they
led anywhere. ``tests/test_zenodo_metadata.py`` checks their shape offline,
which catches a missing field and not a wrong identifier, and
``ASSESSMENT.md`` claimed the lookup had been done without anything to run.

This runs it. For each subject it resolves the identifier against its own
vocabulary and compares the label that comes back with the one the file
declares.

    python tools/verify_subjects.py           # check them all
    python tools/verify_subjects.py --strict  # fail incomplete verification
    python tools/verify_subjects.py --term "Auditory Perception"
                                              # search MeSH for a candidate

Needs the network. It is not part of the test suite for that reason; the
release gate is the place to run it, and it is cheap enough to run by hand
whenever a subject is added.

When MeSH or GEMET gives no answer at all -- no connection, or a server
error on every try -- the identifier is looked up in Zenodo's own copy of
that vocabulary, the entry a record's subjects link to, and the report
names that copy as the source. GEMET went down with the rest of the
European Environment Agency's servers on 27 November 2026 and stayed
down, after everything else in the 2.2.0 release gate had passed. A
vocabulary that answers is never overruled: an identifier it does not
know, or a reply without a label, is not asked of Zenodo.

Strict mode allows only the two explicitly registered EuroSciVoc entries
to remain unverified. Those exceptions are not queried; all other missing
labels, subjects neither the vocabulary nor Zenodo's copy of it confirms,
and unsupported identifiers prevent release.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

if __package__:
    from .zenodo_sync import ssl_context
else:
    from zenodo_sync import ssl_context

METADATA = Path(__file__).resolve().parent.parent / '.zenodo.json'
TIMEOUT = 20

# These exact entries are documented as unconfirmable in ASSESSMENT.md.
# They are exceptions to verification, not successful network lookups.
UNVERIFIED_EXCEPTIONS = frozenset({
    ('http://data.europa.eu/8mn/euroscivoc/1215',
     'EuroSciVoc', 'Signal processing'),
    ('http://data.europa.eu/8mn/euroscivoc/273', 'EuroSciVoc', 'Acoustics'),
})

MESH_DETAILS = 'https://id.nlm.nih.gov/mesh/lookup/details?descriptor={}'
#: Descriptors, not terms: a subject is a descriptor, and the term endpoint
#: answers with the entry terms that lead to one, whose ids are not usable.
MESH_SEARCH = ('https://id.nlm.nih.gov/mesh/lookup/descriptor?label={}'
               '&match=contains&limit=12')
GEMET_CONCEPT = ('https://www.eionet.europa.eu/gemet/getConcept'
                 '?concept_uri=http://www.eionet.europa.eu/gemet/concept/{}'
                 '&language=en')
#: Zenodo's own copy of a vocabulary entry, by the id Zenodo files it
#: under: the vocabulary's code with a prefix, ``mesh:D009146Q000523`` or
#: ``gemet:concept/5449``. A record's subjects link to these entries.
ZENODO_SUBJECT = 'https://zenodo.org/api/subjects/{}'
ZENODO_PREFIX = {'MeSH': 'mesh:', 'GEMET': 'gemet:concept/'}


#: Tries per lookup. GEMET fails now and then and answers a moment later,
#: and twice that stopped a release gate that had passed everything else.
ATTEMPTS = 3


def _get_json(url: str, attempts: int = ATTEMPTS, pause: float = 2.0):
    """The JSON at `url`, trying again after a network failure.

    Only a failure to get an answer is retried: a server error or no
    connection. A 4xx is an answer, about the identifier, and a retry
    would only delay it.
    """
    request = urllib.request.Request(
        url, headers={'Accept': 'application/json',
                      'User-Agent': 'music/verify_subjects'})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT,
                                        context=ssl_context()) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code < 500 or attempt == attempts:
                raise
        except OSError:
            if attempt == attempts:
                raise
        time.sleep(pause)
    raise AssertionError('unreachable')  # pragma: no cover


class Unanswered(Exception):
    """A vocabulary's own service gave no answer: no connection, or a
    server error on every try."""


def _ask(url: str):
    """What a vocabulary's service answers at `url`, as JSON.

    None for an answer that tells nothing: a 4xx, which is about the
    identifier, or a reply that is not JSON. `Unanswered` when no answer
    comes at all, so that Zenodo's copy of the vocabulary can be asked.
    """
    try:
        return _get_json(url)
    except urllib.error.HTTPError as error:
        if error.code < 500:
            return None
        raise Unanswered(url) from error
    except OSError as error:
        raise Unanswered(url) from error
    except ValueError:
        return None


def resolve_mesh(identifier: str) -> str | None:
    """The label MeSH gives a descriptor or a qualified descriptor.

    A plain descriptor is ``D009146``; a topical qualifier appends its own
    code, as ``D009146Q000523`` does, and the pair is looked up as the
    descriptor with the qualifier's label appended -- which is how the
    subject is written in the file. Raises `Unanswered` if MeSH gives no
    answer.
    """
    code = identifier.rsplit('/', 1)[-1]
    descriptor, _, qualifier = code.partition('Q')
    details = _ask(MESH_DETAILS.format(descriptor))
    if not isinstance(details, dict):
        return None
    # The descriptor's own label is the preferred one among its terms; the
    # rest are entry terms that lead to it, and are not what a subject means.
    label = next((term.get('label') for term in details.get('terms', [])
                  if isinstance(term, dict) and term.get('preferred')), None)
    if label is None:
        return None
    if qualifier:
        for entry in details.get('qualifiers', []):
            if entry.get('resource', '').endswith(f'Q{qualifier}'):
                return f"{label}/{entry['label']}"
        return None
    return label


def resolve_gemet(identifier: str) -> str | None:
    """The English preferred label of a GEMET concept.

    The concept URL itself serves a web page; the label comes from GEMET's
    own ``getConcept`` service, which wants the concept URI rather than the
    language-prefixed one a reader is given. Raises `Unanswered` if GEMET
    gives no answer.
    """
    code = identifier.rstrip('/').rsplit('/', 1)[-1]
    payload = _ask(GEMET_CONCEPT.format(code))
    if not isinstance(payload, dict):
        return None
    label = (payload or {}).get('preferredLabel') or {}
    return label.get('string') if isinstance(label, dict) else None


def resolve_on_zenodo(subject: dict) -> str | None:
    """The label Zenodo's own copy of the vocabulary gives the identifier.

    Asked only when the vocabulary itself gave no answer, and only of a
    MeSH or GEMET subject, the two `resolve` queries. The entry that comes
    back must be the one asked for, in the scheme the file declares.
    """
    code = subject['identifier'].rstrip('/').rsplit('/', 1)[-1]
    wanted = ZENODO_PREFIX[subject['scheme']] + code
    try:
        entry = _get_json(ZENODO_SUBJECT.format(wanted))
    except (OSError, ValueError):
        return None
    if (not isinstance(entry, dict) or entry.get('id') != wanted
            or entry.get('scheme') != subject['scheme']):
        return None
    label = entry.get('subject')
    return label if isinstance(label, str) else None


def resolve(subject: dict) -> str | None:
    """The label a vocabulary gives the identifier, or None if it gives none.

    Only MeSH and GEMET are queried, when the declared scheme matches
    the identifier's provider. Other entries, including EuroSciVoc,
    return None without a lookup. Raises `Unanswered` if the vocabulary
    queried gives no answer.
    """
    identifier = subject['identifier']
    parsed = urllib.parse.urlparse(identifier)
    if parsed.scheme not in ('http', 'https'):
        return None
    if (subject['scheme'] == 'MeSH' and parsed.hostname == 'id.nlm.nih.gov'
            and parsed.path.startswith('/mesh/')):
        return resolve_mesh(identifier)
    if (subject['scheme'] == 'GEMET'
            and parsed.hostname in ('eionet.europa.eu', 'www.eionet.europa.eu')
            and parsed.path.startswith('/gemet/')):
        return resolve_gemet(identifier)
    return None


def search(term: str) -> int:
    """Print MeSH descriptors whose label contains `term`."""
    try:
        hits = _get_json(MESH_SEARCH.format(urllib.parse.quote(term)))
    except (OSError, ValueError) as exc:
        print(f'lookup failed: {exc}')
        return 1
    if not hits:
        print(f'no MeSH descriptor contains {term!r}')
        return 1
    for hit in hits:
        print(f"  {hit['resource'].rsplit('/', 1)[-1]:<16} {hit['label']}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--term', help='search MeSH for a candidate subject')
    parser.add_argument('--strict', action='store_true',
                        help='fail unresolved subjects except known entries')
    args = parser.parse_args(argv)
    if args.term:
        return search(args.term)

    subjects = json.loads(METADATA.read_text()).get('subjects', [])
    if not subjects:
        print('no subjects in .zenodo.json')
        return 1

    wrong, unreachable, exceptions, copied = [], [], [], []
    for subject in subjects:
        declared, scheme = subject['term'], subject['scheme']
        entry = (subject['identifier'], scheme, declared)
        if entry in UNVERIFIED_EXCEPTIONS:
            exceptions.append(subject)
            print(f'  ?  {declared:<40} {subject["identifier"]} '
                  '(known exception; not queried, unverified)')
            continue
        try:
            found, on_zenodo = resolve(subject), False
        except Unanswered:
            found, on_zenodo = resolve_on_zenodo(subject), True
        if not isinstance(found, str) or not found:
            unreachable.append(subject)
            why = (f" ({scheme} did not answer, and Zenodo's copy did not "
                   'confirm it)' if on_zenodo else '')
            print(f'  ?  {declared:<40} {subject["identifier"]}{why}')
        elif found.lower() != declared.lower():
            wrong.append((subject, found))
            where = " in Zenodo's copy" if on_zenodo else ''
            print(f'  !  {declared:<40} resolves to {found!r}{where}')
        elif on_zenodo:
            copied.append(subject)
            print(f"  ok {declared:<40} {scheme}, in Zenodo's copy "
                  f'({scheme} did not answer)')
        else:
            print(f'  ok {declared:<40} {scheme}')

    verified = len(subjects) - len(wrong) - len(unreachable) - len(exceptions)
    print(f'\n{verified} of '
          f'{len(subjects)} subjects resolve to the term they declare')
    if copied:
        print(f"{len(copied)} of them in Zenodo's copy of the vocabulary, "
              'whose own service did not answer.')
    if exceptions:
        print(f'{len(exceptions)} known exceptions were not queried and '
              'remain unverified.')
    if unreachable:
        print(f'{len(unreachable)} could not be confirmed: the lookup was '
              'unavailable, returned no label, or is unsupported.')
    if wrong:
        for subject, found in wrong:
            print(f'{subject["identifier"]} is {found!r}, '
                  f'not {subject["term"]!r}')
        return 1
    if args.strict and unreachable:
        print('strict verification failed: unresolved subjects remain')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
