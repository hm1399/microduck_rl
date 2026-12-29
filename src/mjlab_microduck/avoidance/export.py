"""The dedicated 982 → 3 branch of scripts/export.py. No actuator metadata."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from . import DIM, SIGNATURE, TASK
from .policy import Avoidance
from .ppo import read_checkpoint, require


def load_session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    x, = session.get_inputs()
    y, = session.get_outputs()
    require((x.name, x.shape, x.type) == ("observation", [1, DIM], "tensor(float)")
            and (y.name, y.shape, y.type) == ("velocity", [1, 3], "tensor(float)"),
            "Bad upper policy input or output")
    metadata = session.get_modelmeta().custom_metadata_map
    require(json.loads(metadata["avoidance"]) == SIGNATURE and "joint_names" not in metadata,
            "Wrong policy semantics")
    return session


def verify(path, checkpoint):
    state = read_checkpoint(checkpoint)
    model = Avoidance().eval()
    model.load_state_dict(state["policy"])
    file = onnx.load(str(path), load_external_data=False)
    onnx.checker.check_model(file)
    nodes = {n.output[0]: n for n in file.graph.node}
    constants = {t.name: onnx.numpy_helper.to_array(t) for t in file.graph.initializer}
    subs = [n for n in nodes.values() if n.op_type == "Sub" and n.input[0] == "observation"
            and n.input[1] in constants]
    require(len(subs) == 1 and np.array_equal(constants[subs[0].input[1]], model.norm.mean.numpy()),
            "Missing trained input mean")
    scales = [constants[n.input[1]] for n in nodes.values() if n.op_type == "Div"
              and n.input[0] == subs[0].output[0] and n.input[1] in constants]
    require(len(scales) == 1 and np.allclose(scales[0], (model.norm.var+.0025).sqrt().numpy(),
                                             atol=1e-6, rtol=1e-6), "Missing normalization scale")
    sess = load_session(path)
    bounds = np.random.default_rng(42).normal(size=(32, DIM)).astype(np.float32)
    bounds[:4] = 0
    bounds[4:6] *= 1e4
    bounds[4:, -6] = .2
    bounds[4:, -2] = np.tile([0, 13, 14, 15], 7)
    cases = np.concatenate([state["samples"].numpy(), bounds])
    with torch.no_grad():
        expected = model(torch.from_numpy(cases)).numpy()
    actual = np.concatenate([sess.run(None, {"observation": x[None]})[0] for x in cases])
    error = float(np.abs(actual-expected).max())
    require(np.isfinite(actual).all() and np.all(np.abs(actual) <= np.array([.2,.12,.3])+1e-7)
            and np.all(actual[:, 0] >= 0.) and np.all(actual[cases[:, -6] == 0.] == 0.)
            and error <= 1e-5, "Invalid deterministic export")
    return dict(rows=len(cases), real=len(state["samples"]), error=error, shape=[DIM, 3])


def run(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=(TASK,))
    p.add_argument("--checkpoint-file", type=Path, required=True)
    p.add_argument("--onnx-file", type=Path, required=True)
    p.add_argument("--num-envs", type=int, choices=(1,), default=1)
    args = p.parse_args(argv)
    state = read_checkpoint(args.checkpoint_file)
    actor = Avoidance().eval()
    actor.load_state_dict(state["policy"])
    path = args.onnx_file
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(actor, state["samples"][:1], path, dynamo=False, opset_version=17,
                      input_names=["observation"], output_names=["velocity"])
    model = onnx.load(str(path))
    onnx.helper.set_model_props(model, {"avoidance": json.dumps(SIGNATURE, sort_keys=True)})
    onnx.save(model, str(path))
    print("[avoidance] verified", json.dumps(verify(path, args.checkpoint_file)))
