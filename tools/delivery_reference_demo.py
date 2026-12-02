"""Reproduce the reference delivery's digital stimulus checks; no playback."""
import json
from hashlib import sha256
from pathlib import Path
from importlib.metadata import version
import numpy as np
from rdflib import Graph
import music
from music.stimulation.sstim import (
    SSTIM_VERSION, to_sstim_graph, render_sstim, validate_sstim, inspect_sstim,
)
from datetime import datetime, timezone
from music.stimulation.sstim import SessionPlan

out = Path("delivery-evidence")
out.mkdir(exist_ok=True)
cases = {
    "binaural_beats": {"carrier_freq": 200, "beat_freq": 10},
    "monaural_beats": {"carrier_freq": 200, "beat_freq": 10},
    "isochronic_tones": {"carrier_freq": 200, "pulse_rate": 10, "duty_cycle": .3, "ramp_duration": .003},
    "amplitude_modulation": {"carrier_freq": 200, "modulation_freq": 10, "modulation_depth": .75},
    "frequency_modulation": {"carrier_freq": 200, "modulation_freq": 10, "frequency_deviation": 20},
    "modulated_noise": {"noise_type": "pink", "min_freq": 100, "max_freq": 10000, "modulation_freq": 12, "seed": 42},
    "spatial_motion": {"carrier_freq": 440, "motion_rate": .6},
}
rows = []
def digest(path):
    return sha256(path.read_bytes()).hexdigest()
def compare(name, graph, expected):
    path = out / (name + ".ttl")
    graph.serialize(path, format="turtle")
    reloaded = Graph().parse(path, format="turtle")
    assert set(graph) == set(reloaded)
    actual = np.asarray(render_sstim(path))
    expected = np.asarray(expected)
    assert np.array_equal(actual, expected)
    assert np.isfinite(actual).all()
    report = validate_sstim(path)
    assert report.ok, str(report)
    rows.append({"case": name, "input_sha256": digest(path), "exact_same_engine_pcm": True,
                 "shape": list(actual.shape), "finite": True,
                 "sample_sha256_le_f64": sha256(np.ascontiguousarray(actual, dtype="<f8").tobytes()).hexdigest(),
                 "full_profile_passed": bool(report.ok), "sstim_version": SSTIM_VERSION})
for name, kwargs in cases.items():
    kw = dict(duration=.1, sample_rate=48000, **kwargs)
    g = to_sstim_graph(name, base="https://example.org/music/reference/" + name + "/", **kw)
    compare(name, g, getattr(music,name)(**kw))
session = music.StimulationSession(sample_rate=48000,end_ramp=.02,ramp_shape="equal_power")
session.add(music.binaural_beats,duration=.1,gain=.4,beat_freq=9,label="beat")
session.add(music.modulated_noise,duration=.1,ramp=.03,noise_type="pink",seed=17,modulation_freq=6,gain=.1,label="noise")
compare("program",to_sstim_graph(session,base="https://example.org/music/reference/program/"),session.render())
# Full-profile plan; no claim that an execution or a listener exists.
plan_session=music.StimulationSession(sample_rate=8000)
plan_session.add(music.binaural_beats,duration=60,carrier_freq=200,beat_freq=10)
plan=SessionPlan(preset_iri="https://example.org/music/reference/preset",preset_label="Example test preset",created_at=datetime(2026,12,2,tzinfo=timezone.utc),master_volume=.2)
compare("planned-session",to_sstim_graph(plan_session,plan=plan,base="https://example.org/music/reference/plan/"),plan_session.render())
third=[]
for stem in ("am","noise","spatial"):
    p=Path("tests/fixtures")/("sstim_third_party_"+stem+".ttl")
    arguments=p.with_suffix(".render.json")
    kw=json.loads(arguments.read_text())
    actual=np.asarray(render_sstim(p,**kw))
    report=validate_sstim(p)
    assert report.ok and np.isfinite(actual).all()
    target=out/p.name; target.write_bytes(p.read_bytes())
    (out/arguments.name).write_bytes(arguments.read_bytes())
    capability=inspect_sstim(p)
    third.append({"case":stem,"input_sha256":digest(target),"render_args_sha256":digest(out/arguments.name),"generator":capability.generator,"needs":list(capability.needs),"shape":list(actual.shape),"finite":True,"full_profile_passed":bool(report.ok),"sample_sha256_le_f64":sha256(np.ascontiguousarray(actual,dtype="<f8").tobytes()).hexdigest()})
result={"release_commit":"0ffff64d71a6925705563b5091683da2eff0b65c","music_version":music.__version__,"sstim_ontology":SSTIM_VERSION,"sstim_client":version("sstim"),"numpy":np.__version__,"scope":"digital samples only; no physical output, user outcomes, or cross-engine PCM identity","own_roundtrip":rows,"third_party_style_fixtures":third,"ok":True}
(out/"report.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
