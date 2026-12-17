import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from aiohttp import web

from autoenvscaling.rewind.training.train import _build_trainer
from autoenvscaling.training.batch_bridge import STOP_FILE
from autoenvscaling.training.miles.bridge import batch_path, update_receipt_path
from autoenvscaling.training.verl import __main__ as verl_main
from autoenvscaling.training.verl.bridge import WORKER_ERROR, VerlBridgeTrainer
from autoenvscaling.training.verl.router import rollout_router
from autoenvscaling.training.verl.worker import encode_row, run_updates, training_batch
from autoenvscaling.trajectories.export import read_jsonl, write_jsonl_atomic


class ChatMLTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, *, tools, tokenize):
        return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)

    def __call__(self, text, **kwargs):
        return {"input_ids": list(map(ord, text)),
                "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def sample(group="exercise", advantage=0.5):
    return {
        "group_id": group, "advantage": advantage, "role": "solver", "solver_step": 1,
        "messages": [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "action"},
            {"role": "tool", "content": "observation"},
            {"role": "assistant", "content": "answer"},
        ],
    }


def test_chatml_mask_and_collective_padding():
    tokenizer = ChatMLTokenizer()
    _, response, mask = encode_row(tokenizer, sample(), max_tokens=1024)
    assert "".join(chr(t) for t, keep in zip(response, mask, strict=True) if keep) == (
        "action<|im_end|>answer<|im_end|>"
    )
    fields, groups = training_batch(tokenizer, [sample(), sample("zero", 0.0)],
                                    max_tokens=1024, ranks=4)
    assert groups == ["exercise"]
    assert len(fields["input_ids"]) == 4
    assert not any(fields["response_mask"][2]) and not any(fields["advantages"][3])
    with pytest.raises(ValueError, match="no trainable"):
        training_batch(tokenizer, [sample()], max_tokens=2, ranks=1)


@pytest.mark.parametrize(("failure", "batch_size"), [(None, 256), ("publication", 1), ("gradient", 1)])
def test_worker_confirms_only_after_update_checkpoint_and_publication(
    tmp_path, monkeypatch, failure, batch_size,
):
    order = []

    class Batch:
        @classmethod
        def from_dict(cls, **kwargs):
            batch = cls()
            batch.meta_info = kwargs["meta_info"]
            return batch

        def union(self, other):
            return self

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(tensor=lambda x, **kw: x, float32=0, long=0))
    monkeypatch.setitem(sys.modules, "verl", SimpleNamespace(DataProto=Batch))
    monkeypatch.setitem(sys.modules, "verl.utils.metric", SimpleNamespace(reduce_metrics=lambda metrics: metrics))
    row = sample()
    row["messages"][2]["content"] = "observation " * 64
    write_jsonl_atomic(batch_path(tmp_path, 0), [row] * batch_size)
    receipt = update_receipt_path(tmp_path, 0)

    def publish(step):
        assert not receipt.exists()
        order.append(f"publish-{step}")
        if step and failure == "publication":
            raise RuntimeError("sync failed")

    def update(batch):
        order.append("update")
        if batch_size == 256:
            assert sum(batch.meta_info["global_token_num"]) > 131072
        norm = float("nan") if failure == "gradient" else 1.0
        return SimpleNamespace(meta_info={"metrics": {"actor/grad_norm": norm}})

    trainer = SimpleNamespace(
        tokenizer=ChatMLTokenizer(), total_training_steps=1,
        _load_checkpoint=lambda: None,
        _compute_old_log_prob=lambda batch: (Batch(), 0),
        _update_actor=update,
        _save_checkpoint=lambda: order.append("checkpoint"),
        llm_server_manager=SimpleNamespace(get_replicas=lambda: [SimpleNamespace(server_address="127.0.0.1:8080")]),
        checkpoint_manager=SimpleNamespace(update_weights=publish, sleep_replicas=lambda: order.append("sleep")),
        config=SimpleNamespace(actor_rollout_ref=SimpleNamespace(actor=SimpleNamespace())),
    )
    if failure:
        with pytest.raises(RuntimeError, match="sync failed|non-finite gradient"):
            run_updates(trainer, tmp_path, model="qwen", max_tokens=1024, ranks=1, token_budget=1024)
        assert not receipt.exists()
    else:
        run_updates(trainer, tmp_path, model="qwen", max_tokens=1024, ranks=8)
        assert read_jsonl(receipt) == [{"update_index": 0, "step": 1, "group_ids": ["exercise"]}]
    expected = ["publish-0", "sleep", "update"]
    if failure != "gradient":
        expected += ["checkpoint", "publish-1"]
    assert order == expected


async def test_rewind_uses_model_advertised_by_verl_worker(tmp_path):
    args = SimpleNamespace(dry_run_steps=None, bridge_dir=tmp_path, public_base_url=None)
    trainer = _build_trainer(args, {"trainer_backend": "verl"})
    assert isinstance(trainer, VerlBridgeTrainer) and trainer.confirm_updates
    from autoenvscaling.training.miles.bridge import write_ready

    write_ready(Path(tmp_path), 0, "http://worker:1234", model="Qwen/Qwen3.5-9B")
    handle = await trainer.acquire()
    assert handle.endpoint.model == "Qwen/Qwen3.5-9B"


async def test_rollout_router_streams_from_every_replica():
    runners = []
    try:
        async def completion(request):
            return web.Response(text=f"data: {request.app[replica]}\n\n", content_type="text/event-stream")

        replica = web.AppKey("replica", int)
        addresses = []
        for index in range(8):
            app = web.Application()
            app[replica] = index
            app.router.add_post("/v1/chat/completions", completion)
            runner = web.AppRunner(app)
            runners.append(runner)
            await runner.setup()
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            addresses.append(f"127.0.0.1:{runner.addresses[0][1]}")

        with rollout_router(addresses, "qwen", "127.0.0.1", None) as url:
            async with httpx.AsyncClient(base_url=url, trust_env=False) as client:
                models = await client.get("/v1/models")
                assert models.json()["data"][0]["id"] == "qwen"
                for index in (*range(8), 0):
                    async with client.stream(
                        "POST", "/v1/chat/completions", json={"model": "qwen"},
                    ) as result:
                        result.raise_for_status()
                        assert result.headers["content-type"].startswith("text/event-stream")
                        assert await result.aread() == f"data: {index}\n\n".encode()
    finally:
        for runner in runners:
            await runner.cleanup()


async def test_failed_verl_worker_interrupts_acquire_and_update_wait(tmp_path):
    trainer = VerlBridgeTrainer(tmp_path)
    write_jsonl_atomic(tmp_path / WORKER_ERROR, [{"error": "optimizer failed"}])
    with pytest.raises(RuntimeError, match="optimizer failed"):
        await trainer.acquire()
    with pytest.raises(RuntimeError, match="optimizer failed"):
        await trainer._wait_for_update(0)


def test_verl_launch_records_failure_for_controller_after_restart(tmp_path, monkeypatch):
    (tmp_path / STOP_FILE).touch()
    write_jsonl_atomic(tmp_path / WORKER_ERROR, [{"error": "previous worker failed"}])

    def fail(args):
        assert not (tmp_path / STOP_FILE).exists()
        assert not (tmp_path / WORKER_ERROR).exists()
        assert (args.rollout, args.rollout_tp) == ("vllm", 1)
        raise RuntimeError("worker initialization failed")

    monkeypatch.setattr(verl_main, "launch", fail)
    with pytest.raises(RuntimeError, match="worker initialization failed"):
        verl_main.main(["--bridge-dir", str(tmp_path), "--out", str(tmp_path),
                        "--model", "qwen", "--steps", "1", "--devices", "8"])
    assert read_jsonl(tmp_path / WORKER_ERROR) == [{"error": "RuntimeError: worker initialization failed"}]


def test_worker_computes_ref_log_prob_when_kl_loss_enabled(tmp_path, monkeypatch):
    calls = []

    class Batch:
        @classmethod
        def from_dict(cls, **kwargs):
            batch = cls()
            batch.meta_info = kwargs["meta_info"]
            return batch

        def union(self, other):
            calls.append(f"union:{other}")
            return self

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(tensor=lambda x, **kw: x, float32=0, long=0))
    monkeypatch.setitem(sys.modules, "verl", SimpleNamespace(DataProto=Batch))
    monkeypatch.setitem(sys.modules, "verl.utils.metric", SimpleNamespace(reduce_metrics=lambda metrics: metrics))
    write_jsonl_atomic(batch_path(tmp_path, 0), [sample()])

    trainer = SimpleNamespace(
        tokenizer=ChatMLTokenizer(), total_training_steps=1,
        _load_checkpoint=lambda: None,
        _compute_old_log_prob=lambda batch: ("old_lp", 0),
        _compute_ref_log_prob=lambda batch: (calls.append("ref_lp") or "ref_lp"),
        _update_actor=lambda batch: (calls.append("update") or SimpleNamespace(meta_info={"metrics": {"actor/grad_norm": 1.0}})),
        _save_checkpoint=lambda: None,
        llm_server_manager=SimpleNamespace(get_replicas=lambda: [SimpleNamespace(server_address="127.0.0.1:8080")]),
        checkpoint_manager=SimpleNamespace(update_weights=lambda step: None, sleep_replicas=lambda: None),
        config=SimpleNamespace(actor_rollout_ref=SimpleNamespace(actor=SimpleNamespace(use_kl_loss=True))),
    )
    run_updates(trainer, tmp_path, model="qwen", max_tokens=1024, ranks=1)
    assert calls == ["union:old_lp", "ref_lp", "union:ref_lp", "update"]
