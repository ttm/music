"""Publication must stop when a newly automated release check fails."""

from pathlib import Path
import subprocess

import pytest

from tools import release


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(release, 'ROOT', tmp_path)
    (tmp_path / 'pyproject.toml').write_text("version = '1.8.1'\n")
    (tmp_path / 'CITATION.cff').write_text('version: 1.8.1\n')
    (tmp_path / 'CHANGELOG.md').write_text('## [1.8.1] - 2026-09-16\n')
    (tmp_path / 'server.json').write_text(
        '{"version": "1.8.1", "packages": [{"version": "1.8.1"}]}')
    monkeypatch.setattr(release, 'check_repository_state', lambda _: None)
    monkeypatch.setattr(release, 'check_not_on_pypi', lambda _: None)
    return tmp_path


@pytest.mark.parametrize('server', [
    '{"version": "1.8.0", "packages": [{"version": "1.8.1"}]}',
    '{"version": "1.8.1", "packages": [{"version": "1.8.0"}]}',
])
def test_the_registry_s_file_must_name_the_version_twice(checkout, server):
    release.check_versions_agree('1.8.1')
    (checkout / 'server.json').write_text(server)
    with pytest.raises(release.ReleaseError, match='server.json does not'):
        release.check_versions_agree('1.8.1')


def forbid(*args, **kwargs):
    pytest.fail('this operation must not be reached')


@pytest.mark.parametrize('failed_check', [
    'run_examples.py', 'article_coverage.py', 'mass_reconcile.py',
    'verify_subjects.py',
])
def test_a_failed_check_stops_before_build_or_publication(
        failed_check, checkout, monkeypatch):
    reference = checkout / 'functions.py'
    reference.touch()

    def run(*command):
        if any(Path(part).name == failed_check for part in command):
            raise release.ReleaseError(f'{failed_check}: verification failed')
        return ''

    monkeypatch.setattr(release, 'run', run)
    monkeypatch.setattr(release, 'build', forbid)
    monkeypatch.setattr(release, 'publish', forbid)
    with pytest.raises(release.ReleaseError, match=failed_check):
        release.main(['publish', '--mass', str(reference)])


def test_an_invalid_selected_reference_prevents_publication(
        checkout, monkeypatch):
    monkeypatch.setattr(release, 'run', forbid)
    monkeypatch.setattr(release, 'build', forbid)
    monkeypatch.setattr(release, 'publish', forbid)
    with pytest.raises(release.ReleaseError, match='MASS'):
        release.main(['publish', '--mass', str(checkout / 'absent')])


def test_external_checks_share_the_reference_and_show_exceptions(
        checkout, monkeypatch, capsys):
    reference = checkout / 'functions.py'
    reference.touch()
    commands = []

    def run(*command):
        commands.append(command)
        if any(part.endswith('verify_subjects.py') for part in command):
            return '17 confirmed; 2 documented EuroSciVoc exceptions'
        return 'check summary'

    monkeypatch.setattr(release, 'run', run)
    release.run_gate(str(reference))
    external = {Path(command[1]).name: command[2:] for command in commands
                if command[1].endswith(('.py',))}
    for script in ('article_coverage.py', 'mass_reconcile.py'):
        options = external[script]
        assert options[options.index('--mass') + 1] == str(reference.resolve())
    assert '--strict' in external['article_coverage.py']
    assert '--strict' in external['verify_subjects.py']
    assert '2 documented EuroSciVoc exceptions' in capsys.readouterr().out


def test_verify_runs_checks_without_requiring_an_unpublished_version(
        checkout, monkeypatch, capsys):
    monkeypatch.setattr(release, 'check_repository_state', forbid)
    monkeypatch.setattr(release, 'check_not_on_pypi', forbid)
    monkeypatch.setattr(release, 'publish', forbid)
    seen = []
    monkeypatch.setattr(release, 'run_gate', lambda mass: seen.append(mass))
    monkeypatch.setattr(release, 'build', lambda: seen.append('built'))

    assert release.main(['verify', '--mass', 'selected-checkout']) == 0
    assert seen == ['selected-checkout', 'built']
    assert 'nothing was published' in capsys.readouterr().out


@pytest.mark.parametrize('skip_gate', [False, True])
def test_a_failed_installed_wheel_check_prevents_publication(
        checkout, monkeypatch, skip_gate, capsys):
    monkeypatch.setattr(release, 'run_gate', lambda _: None)
    monkeypatch.setattr(release, 'publish', forbid)
    wheel_checked = []

    def run(*command):
        if command[1:3] == ('-m', 'build'):
            dist = checkout / 'dist'
            dist.mkdir()
            (dist / 'music-1.8.1-py3-none-any.whl').touch()
        if any(part.endswith('check_wheel.py') for part in command):
            wheel_checked.append(command[-1])
            raise release.ReleaseError('installed wheel is broken')
        return ''

    monkeypatch.setattr(release, 'run', run)
    args = ['publish'] + (['--skip-gate'] if skip_gate else [])
    with pytest.raises(release.ReleaseError, match='wheel is broken'):
        release.main(args)
    assert wheel_checked == [
        str(checkout / 'dist' / 'music-1.8.1-py3-none-any.whl')]
    if skip_gate:
        assert 'SKIPPED' in capsys.readouterr().out


def publishing(monkeypatch, runs=('', '', '77'), fails=()):
    """`release.run`, for a tag whose run GitHub lists at the third look."""
    listed, commands = iter(runs), []

    def run(*command):
        commands.append(' '.join(command))
        if any(commands[-1].startswith(failing) for failing in fails):
            raise release.ReleaseError('failed')
        if command[:3] == ('gh', 'run', 'list'):
            return next(listed)
        return 'a' * 40 if command[1] == 'rev-parse' else ''

    monkeypatch.setattr(release, 'run', run)
    monkeypatch.setattr(release.time, 'sleep', lambda seconds: None)
    monkeypatch.setattr(release, 'release_notes', lambda version: 'notes')
    return commands


def test_a_release_is_made_after_its_upload_and_the_upload_after_its_tag(
        checkout, monkeypatch):
    commands = publishing(monkeypatch)
    release.publish('1.8.1')
    done = [command for command in commands
            if not command.startswith('gh run list')]
    assert [command.split(' ')[:3] for command in done] == [
        ['git', 'rev-parse', 'HEAD'], ['git', 'tag', '-a'],
        ['git', 'push', '--quiet'], ['gh', 'run', 'watch'],
        ['gh', 'release', 'create']]
    assert done[1].startswith(f"git tag -a v1.8.1 {'a' * 40}")
    assert done[2].endswith('origin v1.8.1')
    assert 'watch 77 --exit-status' in done[3]
    assert (checkout / 'dist' / 'release-notes.md').read_text() == 'notes'


@pytest.mark.parametrize('runs, fails, match', [
    (('77',), ('gh run watch',), 'upload of 1.8.1 failed.*rerun 77'),
    (('',) * 30, (), 'started no run'),
    (('77',), ('git push',), 'failed')])
def test_no_release_is_made_of_what_was_not_uploaded(
        checkout, monkeypatch, runs, fails, match):
    """Zenodo archives what is released on GitHub, and keeps it."""
    commands = publishing(monkeypatch, runs, fails)
    with pytest.raises(release.ReleaseError, match=match):
        release.publish('1.8.1')
    assert not any('release create' in command for command in commands)


def test_an_upload_tried_again_is_announced_without_a_second_tag(
        checkout, monkeypatch):
    commands = publishing(monkeypatch, ('77',))
    monkeypatch.setattr(release, 'run_gate', forbid)
    monkeypatch.setattr(release, 'build', forbid)
    assert release.main(['announce']) == 0
    assert [command.split(' ')[:3] for command in commands] == [
        ['gh', 'run', 'list'], ['gh', 'run', 'watch'],
        ['gh', 'release', 'create']]


def test_the_upload_is_the_one_pypi_was_told_to_trust():
    """PyPI knows the workflow by its file's name and its environment, and
    the documented procedure says both. Only the job that uploads can prove
    who it is."""
    path = release.ROOT / '.github' / 'workflows' / 'publish.yml'
    if not path.is_file():
        pytest.skip('the source distribution does not carry .github/')
    workflow = path.read_text()
    build, upload = workflow.split('\n  pypi:\n')
    assert 'id-token' not in build and 'id-token: write' in upload
    assert 'name: pypi\n' in upload
    assert "tags: ['v*']" in build and 'branches' not in workflow
    procedure = ' '.join((release.ROOT / 'RELEASING.md').read_text().split())
    assert ('workflow `publish.yml` and environment `pypi`' in procedure)


def test_failed_commands_preserve_the_report_alongside_warnings(monkeypatch):
    def failed(*args, **kwargs):
        return subprocess.CompletedProcess(
            args[0], 1, stdout='wrong scientific result',
            stderr='unrelated warning')

    monkeypatch.setattr(release.subprocess, 'run', failed)
    with pytest.raises(release.ReleaseError) as error:
        release.run('check')
    assert 'wrong scientific result' in str(error.value)
    assert 'unrelated warning' in str(error.value)


def test_an_entry_without_a_headline_stops_before_the_gate(checkout,
                                                            monkeypatch):
    """The Zenodo summary is written after publication; its input is not."""
    (checkout / 'CHANGELOG.md').write_text(
        '## [1.8.1] - 2026-09-16\n\n### Fixed\n\n'
        '- **Headed.** Explained.\n- Not headed.\n')
    monkeypatch.setattr(release, 'run_gate', forbid)
    monkeypatch.setattr(release, 'build', forbid)
    with pytest.raises(release.ReleaseError, match="'Not headed.'"):
        release.main(['verify'])
