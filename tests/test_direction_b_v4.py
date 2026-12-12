"""Exercise the actual embedded factory and paired screen before Kaggle runs."""
import sys
from pathlib import Path

from test_direction_b import make_scalable_meta, run_closed_loop, _actions_bytes_and_array

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebook"))
import build_direction_b_notebooks as builder


def test_v4_screen():
    harness = {}
    exec(builder.DIRB_HARNESS_SRC, harness)
    for *_, nb in builder.v4_specs():
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "screen", "exec")
    meta = make_scalable_meta()
    hashes = {}
    for name in sorted(set(sum(builder.V4_GROUPS.values(), []))):
        for temp in (289., 298.):
            policy = harness["make_policy"](name, meta, None)
            actions, _ = run_closed_loop(policy, meta, steps=36, start_hour=5.,
                                         init_temp=temp, oat_fn=lambda k, hour: temp)
            assert policy.guarded_steps == 0
            hashes[name, temp] = _actions_bytes_and_array(actions)[1]
    assert hashes["25_dirb_v3_combo", 289.] == hashes["27_v4_cool15", 289.]
    assert hashes["25_dirb_v3_combo", 298.] != hashes["27_v4_cool15", 298.]


def test_submission_matches_combo():
    harness = {}
    exec(builder.DIRB_HARNESS_SRC, harness)
    *_, nb = next(builder.v4_submission_specs())
    ns = {"IS_RERUN": True}
    for cell in nb["cells"][1:]:
        compile("".join(cell["source"]), "v4_submit", "exec")
    exec("".join(nb["cells"][3]["source"]), ns)
    from direction_b_policy import DirectionBPolicy
    from pillars_policy import SafeSubmissionMixin

    class SubmissionPolicy(SafeSubmissionMixin, DirectionBPolicy):
        pass

    for temp in (289., 298.):
        meta = make_scalable_meta()
        ref = harness["make_policy"]("31_v4_combo", meta, None)
        sub = SubmissionPolicy(meta, None, **ns["SUB_KWARGS"])
        digests = []
        for policy in (ref, sub):
            acts, _ = run_closed_loop(policy, meta, steps=180, start_hour=5.,
                                      init_temp=temp, oat_fn=lambda k, hour: temp)
            digests.append(_actions_bytes_and_array(acts)[1])
        assert digests[0] == digests[1]
        assert ref.guarded_steps == getattr(sub, "_safe_guarded_steps", 0) == 0
