"""Plumbing tests for dump_logits / onnx_tools on a tiny ONNX graph that mimics DecisionModel's I/O,
using the user's own build_prompt_sequence (copied verbatim) and a fake fast tokenizer."""
from typing import Any, List, Tuple

import numpy as np
import onnx
import pytest
import tldextract
from onnx import TensorProto, helper, numpy_helper

import dump_logits as dl
import onnx_tools as ot
import urlprep as up
from test_urlprep import TOK

up.set_extractor(tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None), suffix_list_urls=(), cache_dir=None)


# ---- verbatim copy of lightning_full_train_v2.build_prompt_sequence (as pasted by the user) ----
def build_prompt_sequence(tok: Any, url: str, order: List[int], max_len: int = 512, head_max_len: int = 192) -> Tuple[List[int], List[int]]:
    opts = ["legitimate", "phishing"]
    head_text = "choice question: Is this URL legitimate or phishing?"
    head_ids = tok(head_text, add_special_tokens=False)["input_ids"]
    opt_ids = []
    for i in order:
        opt_tokens = tok(" " + opts[i], add_special_tokens=False, truncation=True, max_length=48)["input_ids"]
        opt_ids.append([tok.mask_token_id] + opt_tokens)
    opt_budget = head_max_len - sum(len(o) for o in opt_ids)
    if opt_budget < 16:
        per = max(4, (head_max_len - 16) // max(1, len(opt_ids)))
        opt_ids = [o[:per] for o in opt_ids]
        opt_budget = head_max_len - sum(len(o) for o in opt_ids)
    head_ids = head_ids[: max(8, opt_budget)]
    ids = [tok.cls_token_id] + head_ids + [tok.sep_token_id]
    markers: List[int] = []
    for o in opt_ids:
        markers.append(len(ids))
        ids.extend(o)
    ids.append(tok.sep_token_id)
    room = max(0, max_len - len(ids) - 1)
    clean_url = url.replace(tok.mask_token, " ")
    url_tokens = tok(clean_url, add_special_tokens=False)["input_ids"][:room]
    ids = ids + url_tokens + [tok.sep_token_id]
    return ids[:max_len], markers


RNG = np.random.default_rng(0)
VOCAB, D, H = 65536, 32, 512
E = (RNG.normal(size=(VOCAB, D)) * 0.5).astype(np.float32)
W1 = (RNG.normal(size=(D, H)) * 0.3).astype(np.float32)
W2 = (RNG.normal(size=(H, 1)) * 0.3).astype(np.float32)


def tiny_model(path):
    """ids -> embed -> gather the 2 [MASK] positions -> MLP -> [B,2] logits, masked_fill(~marker_mask, -1e4)."""
    inp = [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["b", "s"]),
           helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["b", "s"]),
           helper.make_tensor_value_info("marker_pos", TensorProto.INT64, ["b", 2]),
           helper.make_tensor_value_info("marker_mask", TensorProto.BOOL, ["b", 2]),
           helper.make_tensor_value_info("qtype", TensorProto.INT64, ["b"])]
    out = [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["b", 2])]
    inits = [numpy_helper.from_array(E, "E"), numpy_helper.from_array(W1, "W1"), numpy_helper.from_array(W2, "W2"),
             numpy_helper.from_array(np.array([2], dtype=np.int64), "ax2"),
             numpy_helper.from_array(np.array(-1e4, dtype=np.float32), "neg")]
    nodes = [helper.make_node("Gather", ["E", "input_ids"], ["h"], axis=0),
             helper.make_node("Unsqueeze", ["marker_pos", "ax2"], ["mp"]),
             helper.make_node("GatherND", ["h", "mp"], ["m"], batch_dims=1),
             helper.make_node("MatMul", ["m", "W1"], ["a1"]),
             helper.make_node("Relu", ["a1"], ["r"]),
             helper.make_node("MatMul", ["r", "W2"], ["o"]),
             helper.make_node("Squeeze", ["o", "ax2"], ["sq"]),
             helper.make_node("Where", ["marker_mask", "sq", "neg"], ["logits"])]
    g = helper.make_graph(nodes, "tiny", inp, out, inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    onnx.checker.check_model(m)
    onnx.save(m, str(path))
    return str(path)


def np_ref(feeds):
    h = E[feeds["input_ids"]]
    m = np.take_along_axis(h, feeds["marker_pos"][:, :, None], axis=1)
    o = (np.maximum(m @ W1, 0) @ W2)[:, :, 0]
    return np.where(feeds["marker_mask"], o, -1e4).astype(np.float32)


URLS = ["https://syzszz.com/", "https://killercoda.com/docs/start", "https://ntwananotech.co.za/fayiii/surport.php",
        "https://taxasnovas.online/?0sOveAeSuq8RS6M=", "http://allegrolokalnie.ofertaa7564254535876.sbs/oferta/robot-koszacy",
        "https://l.wl.co/l?u=https%3A%2F%2Fqr-codes.io%2FVciZdS", "https://" + ".".join(f"l{i}" for i in range(60)) + ".evil.top/" + "x/" * 300]


def test_build_batch_pads_and_marks_correctly():
    b = dl.build_batch(TOK, URLS, build_prompt_sequence, [0, 1])
    assert b["input_ids"].shape[0] == len(URLS) and b["marker_pos"].shape == (len(URLS), 2)
    for i in range(len(URLS)):
        assert (b["input_ids"][i, b["marker_pos"][i]] == TOK.mask_token_id).all()
        assert b["attention_mask"][i].sum() <= 512
    # order B puts the options in the other order: the tokens after each [MASK] differ from order A
    bb = dl.build_batch(TOK, URLS[:1], build_prompt_sequence, [1, 0])
    ba = dl.build_batch(TOK, URLS[:1], build_prompt_sequence, [0, 1])
    p0 = ba["marker_pos"][0, 0]
    assert not np.array_equal(bb["input_ids"][0, p0 + 1: p0 + 4], ba["input_ids"][0, p0 + 1: p0 + 4])


def test_dump_pipeline_batch_invariance_and_matches_numpy(tmp_path):
    path = tiny_model(tmp_path / "tiny.onnx")
    sess = ot.make_session(path)
    infer = dl.onnx_infer(sess)
    z1 = dl.run_batches(infer, TOK, URLS, build_prompt_sequence, [0, 1], bs=1)
    z4 = dl.run_batches(infer, TOK, URLS, build_prompt_sequence, [0, 1], bs=4)
    assert np.allclose(z1, z4, atol=1e-4)  # padding / length-sorting must not change results
    ref = np.concatenate([np_ref(dl.build_batch(TOK, [u], build_prompt_sequence, [0, 1])) for u in URLS])
    assert np.allclose(z1, ref, atol=1e-4)


def test_prep_modes_fit_under_room():
    room = up.compute_room(TOK)
    for mode in ("none", "canon", "fit"):
        p = dl.prep_urls(URLS, mode, TOK, 512, 192)
        assert len(p) == len(URLS)
    fitted = dl.prep_urls(URLS, "fit", TOK, 512, 192)
    assert all(len(TOK(u, add_special_tokens=False)["input_ids"]) <= room for u in fitted)


def test_quantize_bench_parity(tmp_path):
    fp32 = tiny_model(tmp_path / "m.onnx")
    int8 = ot.quantize(fp32, str(tmp_path / "m.int8.onnx"))
    assert ot.size_mb(int8) < ot.size_mb(fp32) * 0.6
    s32, s8 = ot.make_session(fp32), ot.make_session(int8)
    feeds = [dl.build_batch(TOK, [u], build_prompt_sequence, [0, 1]) for u in URLS]
    b = ot.bench(s8, feeds, warmup=2)
    assert b["p50_ms"] > 0 and b["p95_ms"] >= b["p50_ms"] and b["n"] == len(URLS)
    p = ot.parity(ot.run_all(s32, feeds), ot.run_all(s8, feeds))
    assert np.isfinite(list(p.values())).all() and p["max_abs_dlogit"] < 0.5
    assert 0 <= p["decision_flip_rate"] <= 1


def test_consistency_loss_math_mirror():
    """numpy mirror of consistency_loss.cross_order_loss (torch isn't installable in my sandbox)."""
    def sm(z):
        e = np.exp(z - z.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)

    r = np.random.default_rng(1)
    za, y = r.normal(size=(64, 2)), r.integers(0, 2, 64)
    zb_consistent = za[:, ::-1]                       # same beliefs, slots swapped
    pa, pb = sm(za), sm(zb_consistent)[:, ::-1]
    assert np.allclose(pa, pb)
    kl = lambda p, q: (p * np.log(p / q)).sum(-1).mean()
    assert abs(0.5 * (kl(pa, pb) + kl(pb, pa))) < 1e-12
    zb = r.normal(size=(64, 2))
    pb2 = sm(zb)[:, ::-1]
    assert 0.5 * (kl(pa, pb2) + kl(pb2, pa)) > 0
    # target slot for order B is 1 - y: CE on raw slots == CE on canonical-order probabilities at class y
    ce_slots = -np.log(sm(zb)[np.arange(64), 1 - y])
    ce_canon = -np.log(pb2[np.arange(64), y])
    assert np.allclose(ce_slots, ce_canon)
