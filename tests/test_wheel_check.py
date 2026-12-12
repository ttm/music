"""A wheel check must not quietly test the editable checkout instead."""
from pathlib import Path
import re
import subprocess
import sys
import zipfile

import pytest

from tools.check_wheel import (ROOT, SMOKE, WheelCheckError, check_wheel,
                               main, wheel_version)
from tools.wheel_smoke import COMMANDS


def _wheel(tmp_path, package, name='music', version='9.9.9', description='',
           commands=()):
    """A local wheel fixture that pip can install without a build backend."""
    directory = f'{name}-{version}.dist-info'
    contents = {
        f'{directory}/METADATA': (
            f'Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n'
            + (f'\n{description}' if description else '')),
        f'{directory}/WHEEL': (
            'Wheel-Version: 1.0\nGenerator: music-wheel-test\n'
            'Root-Is-Purelib: true\nTag: py3-none-any\n'),
        **package,
    }
    if commands:
        contents[f'{directory}/entry_points.txt'] = (
            '[console_scripts]\n' + ''.join(
                f'{command} = {target}\n' for command, target in commands))
    record = f'{directory}/RECORD'
    contents[record] = ''.join(f'{path},,\n' for path in [*contents, record])
    path = tmp_path / f'{name}-{version}-py3-none-any.whl'
    with zipfile.ZipFile(path, 'w') as archive:
        for filename, data in contents.items():
            archive.writestr(filename, data)
    return path


def _checkout_package():
    """The checkout's modules, as a wheel carries them."""
    package = {path.relative_to(ROOT).as_posix(): path.read_bytes()
               for path in (ROOT / 'music').rglob('*.py')}
    package['music/py.typed'] = b''
    return package


def _declared_commands():
    """The commands pyproject.toml declares, as (name, target) pairs."""
    section = re.search(r'^\[project\.scripts\]\n(.*?)(?=^\[|\Z)',
                        (ROOT / 'pyproject.toml').read_text('utf-8'),
                        re.S | re.M)
    return re.findall(r'^([\w.-]+)\s*=\s*["\']([^"\']+)["\']',
                      section.group(1), re.M)


def test_the_smoke_runs_the_commands_pyproject_declares():
    """The smoke cannot read the checkout, so it keeps its own copy."""
    assert COMMANDS == _declared_commands()


def test_wheel_smoke_uses_the_installed_artifact_and_its_own_version(
        tmp_path, monkeypatch):
    """A fake release version distinguishes the artifact from the checkout."""
    wheel = _wheel(tmp_path, _checkout_package(),
                   description=(ROOT / 'README.md').read_text('utf-8'),
                   commands=COMMANDS)
    monkeypatch.setenv('PYTHONPATH', str(ROOT))

    report = check_wheel(wheel)

    assert 'installed music 9.9.9 from ' in report
    assert 'wheel smoke passed' in report
    installed = Path(report.splitlines()[0].split(' from ', 1)[1])
    assert not installed.is_relative_to(ROOT)
    assert not installed.exists(), 'the temporary install must be cleaned up'


@pytest.mark.parametrize('description, failure', [
    ('No code to copy.\n', 'no Python quickstart'),
    ('```python\nimport numpy, music\n'
     'music.write_wav_mono(numpy.zeros(143325), "scale.wav",'
     ' normalize=False)\n```\n', 'scale.wav has a silent note'),
])
def test_the_quickstart_pypi_shows_must_run_and_be_heard(
        tmp_path, description, failure):
    """The wheel's description is the first code a newcomer copies."""
    wheel = _wheel(tmp_path, _checkout_package(), description=description)
    with pytest.raises(WheelCheckError, match=failure):
        check_wheel(wheel)


@pytest.mark.parametrize('commands, server, failure', [
    ((), None, r"declares the commands \[\], not \[\('music-mcp'"),
    ((('music-mcp', 'music.mcp:serve'),), None,
     r"declares the commands \[\('music-mcp', 'music.mcp:serve'\)\]"),
    (COMMANDS, 'def main(argv):\n    print("music-mcp 0.0.0")\n',
     r"music-mcp --version said 'music-mcp 0.0.0\\n'"),
    (COMMANDS, 'def main(argv):\n    raise SystemExit(2)\n',
     'music-mcp --version exited with 2'),
])
def test_the_command_the_wheel_declares_must_answer_for_its_version(
        tmp_path, commands, server, failure):
    """The tests import the server from the checkout, never the wheel's."""
    package = _checkout_package()
    if server is not None:
        package['music/mcp.py'] = server.encode()
    wheel = _wheel(tmp_path, package,
                   description=(ROOT / 'README.md').read_text('utf-8'),
                   commands=commands)
    with pytest.raises(WheelCheckError, match=failure):
        check_wheel(wheel)


def test_a_wheel_without_music_cannot_borrow_the_editable_checkout(
        tmp_path, monkeypatch):
    wheel = _wheel(tmp_path, {})
    monkeypatch.setenv('PYTHONPATH', str(ROOT))

    with pytest.raises(WheelCheckError, match='wheel has no music package'):
        check_wheel(wheel)


def test_a_wheel_cannot_report_an_unrelated_imported_version(tmp_path):
    wheel = _wheel(tmp_path, {
        'music/__init__.py': '__version__ = "0.0.0"\n',
        'music/py.typed': '',
    })
    with pytest.raises(WheelCheckError, match='imported version 0.0.0'):
        check_wheel(wheel)


def test_a_wheel_must_carry_the_type_marker(tmp_path):
    wheel = _wheel(tmp_path, {'music/__init__.py': ''})
    with pytest.raises(WheelCheckError, match='missing music/py.typed'):
        check_wheel(wheel)


def test_a_partial_wheel_cannot_borrow_a_submodule_from_elsewhere(tmp_path):
    foreign = tmp_path / 'foreign'
    foreign.mkdir()
    (foreign / 'fallback.py').write_text('value = 42\n')
    wheel = _wheel(tmp_path, {
        'music/__init__.py': (
            f'__path__.append({str(foreign)!r})\n'
            'from . import fallback\n__version__ = "9.9.9"\n'),
        'music/py.typed': '',
    })
    with pytest.raises(WheelCheckError,
                       match='music.fallback came from outside the wheel'):
        check_wheel(wheel)


def test_distribution_metadata_cannot_come_from_another_install(tmp_path):
    """Matching metadata elsewhere cannot validate an incomplete wheel."""
    target = tmp_path / 'installed'
    package = target / 'music'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('__version__ = "9.9.9"\n')
    (package / 'py.typed').touch()
    foreign = tmp_path / 'foreign'
    info = foreign / 'music-9.9.9.dist-info'
    info.mkdir(parents=True)
    (info / 'METADATA').write_text(
        'Metadata-Version: 2.1\nName: music\nVersion: 9.9.9\n')
    (info / 'RECORD').write_text('music-9.9.9.dist-info/METADATA,,\n')
    bootstrap = (
        'import runpy,sys; sys.path.insert(0,sys.argv[1]); '
        'sys.argv=sys.argv[2:]; '
        'runpy.run_path(sys.argv[0],run_name="__main__")')

    result = subprocess.run(
        [sys.executable, '-I', '-c', bootstrap, str(foreign), str(SMOKE),
         '--target', str(target), '--version', '9.9.9'],
        cwd=tmp_path, capture_output=True, text=True)

    assert result.returncode != 0
    assert 'metadata came from outside the wheel' in result.stderr


def test_a_wheel_for_another_project_is_refused(tmp_path):
    wheel = _wheel(tmp_path, {}, name='unrelated')
    with pytest.raises(WheelCheckError, match='expected music'):
        wheel_version(wheel)


def test_missing_wheel_fails_without_using_the_installed_package(
        tmp_path, capsys):
    assert main(['--wheel', str(tmp_path / 'missing.whl')]) == 1
    assert 'not a wheel file' in capsys.readouterr().err
