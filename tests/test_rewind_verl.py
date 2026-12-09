import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from autoenvscaling.rewind.training.train import _build_trainer
from autoenvscaling.training.miles.bridge import batch_path, update_receipt_path
from autoenvscaling.training.verl.bridge import VerlBridgeTrainer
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


@pytest.mark.parametrize("failure", [None, "publication", "gradient"])
def test_worker_confirms_only_after_update_checkpoint_and_publication(tmp_path, monkeypatch, failure):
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
    write_jsonl_atomic(batch_path(tmp_path, 0), [sample()])
    receipt = update_receipt_path(tmp_path, 0)

    def publish(step):
        assert not receipt.exists()
        order.append(f"publish-{step}")
        if step and failure == "publication":
            raise RuntimeError("sync failed")

    def update(batch):
        order.append("update")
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
        run_updates(trainer, tmp_path, model="qwen", max_tokens=1024, ranks=1, token_budget=1024)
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
