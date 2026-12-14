"""Scoped instrumentation for the pinned Ouro decoder."""
import hashlib
from contextlib import ExitStack, contextmanager

import torch

from projection import project

MODEL_REVISION = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
WEIGHT_SHA256 = "58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af"
CODE_BLOBS = {
    "config.json": "3c30cf9918b3a881cc2d020f490deb01b75556a8",
    "configuration_ouro.py": "ed783160ba1a64292bb0b060bb0e2e920afbe3b2",
    "merges.txt": "69503b13f727ba3812b6803e97442a6de05ef5eb",
    "modeling_ouro.py": "daf1cc7b84d22cf67dd903528240590a407e2d84",
    "special_tokens_map.json": "b4ba320a61e7ea7943bd8d0a11666e53820af952",
    "tokenizer.json": "5046b313b3e16fa14cd3662ef70c105b08c92092",
    "tokenizer_config.json": "b5a0c01a64da3076bcbb3ea0251f57cf0c7af7d4",
    "vocab.json": "6a22c055228041f2f7b055686644c157cb5d21fc",
}


def load_model(path, device, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = path.resolve()
    for name, expected in CODE_BLOBS.items():
        body = (path / name).read_bytes()
        digest = hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest()
        if digest != expected:
            raise ValueError(f"Unexpected checkpoint file revision: {path / name}")
    weights = path / "model.safetensors"
    with weights.open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != WEIGHT_SHA256:
        raise ValueError(f"Unexpected weights: {weights}")

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=True,
        dtype=dtype, attn_implementation="sdpa",
    ).eval().to(device)
    model.early_exit_threshold = None
    model.early_exit_step = None
    if (model.model.total_ut_steps, len(model.model.layers), model.config.hidden_size,
        model.config.intermediate_size) != (4, 24, 2048, 5632):
        raise ValueError("Unexpected Ouro architecture")
    return model, tokenizer


def forward(model, ids, cache=None, readout_depth=4):
    return model(
        input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1,
        exit_at_step=readout_depth - 1, use_weighted_exit=False,
    )


@contextmanager
def dense_depth(model, depth):
    config = model.config
    original = model.model.total_ut_steps, config.total_ut_steps
    model.model.total_ut_steps = config.total_ut_steps = depth
    try:
        yield
    finally:
        model.model.total_ut_steps, config.total_ut_steps = original


class DecodeIntervention:
    """Hold only one decode call's anchors and traces, indexed by physical layer."""

    def __init__(self, model, layers, arm="dense", passes=(), rank=0, factors=None, trace=False):
        self.model = model
        self.layers = layers
        self.arm = arm
        self.passes = passes
        self.rank = rank
        self.factors = factors
        self.trace_enabled = trace
        self.active = False
        self.anchors = {}
        self.inputs = {}
        self.current_pass = {}
        self.hooks = ExitStack()

    def __enter__(self):
        try:
            for index in self.layers:
                layer = self.model.model.layers[index]

                def capture_pass(_layer, _args, kwargs, index=index):
                    if self.active:
                        self.current_pass[index] = kwargs["current_ut"] + 1

                hook = layer.register_forward_pre_hook(capture_pass, with_kwargs=True)
                self.hooks.callback(hook.remove)
                mlp = layer.mlp
                native = mlp.forward
                had_instance_method = "forward" in vars(mlp)

                def restore(mlp=mlp, native=native, had_instance_method=had_instance_method):
                    if had_instance_method:
                        mlp.forward = native
                    else:
                        del mlp.forward

                self.hooks.callback(restore)

                def apply(x, index=index, mlp=mlp, native=native):
                    if not self.active:
                        return native(x)
                    return self.mlp_forward(index, mlp, native, x)

                mlp.forward = apply
        except BaseException:
            self.hooks.close()
            raise
        return self

    def __exit__(self, *exc):
        self.hooks.close()

    @staticmethod
    def down(mlp, gate, up):
        return mlp.down_proj(mlp.act_fn(gate) * up)

    def mlp_forward(self, layer, mlp, native, x):
        pass_number = self.current_pass[layer]
        if self.trace_enabled:
            self.inputs[layer, pass_number] = x.detach()
        if pass_number == 1 and self.arm in ("anchor", "anchored"):
            gate, up = mlp.gate_proj(x), mlp.up_proj(x)
            self.anchors[layer] = (x, gate, up)
            return self.down(mlp, gate, up)
        if self.arm == "dense" or pass_number not in self.passes:
            return native(x)
        if self.arm == "direct":
            gate, up = project(x, self.factors[layer], self.rank).chunk(2, dim=-1)
        else:
            anchor, gate, up = self.anchors[layer]
            if self.arm == "anchored" and self.rank > 0:
                delta_gate, delta_up = project(x - anchor, self.factors[layer], self.rank).chunk(2, dim=-1)
                gate, up = gate + delta_gate, up + delta_up
            if pass_number == self.passes[-1]:
                del self.anchors[layer]
        return self.down(mlp, gate, up)

    def decode(self, ids, cache):
        if ids.ndim != 2 or ids.shape[1] != 1 or cache is None:
            raise ValueError("Instrumentation requires exactly one new token per cached batch row")
        self.active = True
        try:
            result = forward(self.model, ids, cache)
            if self.trace_enabled:
                trace = torch.stack([
                    torch.stack([self.inputs[layer, p][:, 0] for p in range(1, 5)], dim=1)
                    for layer in self.layers
                ])
                return result, trace
            return result
        finally:
            self.active = False
            self.anchors.clear()
            self.inputs.clear()
            self.current_pass.clear()
