"""Offline inference safeguards; no real model downloads in tests."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.inference.generate import generation_budget, load_generator


def test_generation_budget_is_context_bounded():
    assert generation_budget(100, 256, 1024) == 156
    assert generation_budget(100, 256, 50) == 50
    with pytest.raises(ValueError, match='Shorten'):
        generation_budget(256, 256, 10)
    with pytest.raises(ValueError, match='positive'):
        generation_budget(10, 256, 0)


@pytest.fixture
def fake_loaders(monkeypatch):
    load_generator.cache_clear()
    tokenizer = SimpleNamespace(pad_token='[PAD]', eos_token='[EOS]')
    base = Mock()
    model_loader = Mock(return_value=base)
    tokenizer_loader = Mock(return_value=tokenizer)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(float32='float32'))
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=model_loader),
        AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer_loader)))
    yield model_loader, tokenizer_loader, base
    load_generator.cache_clear()


def test_generator_cached_between_requests(fake_loaders):
    model_loader, tokenizer_loader, model = fake_loaders
    assert load_generator('local-model') == load_generator('local-model')
    model_loader.assert_called_once()
    tokenizer_loader.assert_called_once()
    model.eval.assert_called_once()


def test_adapter_base_loaded_then_attached_once(monkeypatch, fake_loaders):
    model_loader, tokenizer_loader, model = fake_loaders
    adapter_loader = Mock(return_value=model)
    monkeypatch.setitem(sys.modules, 'peft', SimpleNamespace(
        PeftConfig=SimpleNamespace(from_pretrained=lambda _: SimpleNamespace(base_model_name_or_path='actual-base')),
        PeftModel=SimpleNamespace(from_pretrained=adapter_loader)))
    load_generator('ignored-model', 'local-adapter')
    load_generator('ignored-model', 'local-adapter')
    model_loader.assert_called_once_with('actual-base', torch_dtype='float32')
    adapter_loader.assert_called_once_with(model, 'local-adapter')
    tokenizer_loader.assert_called_once_with('local-adapter')


def test_compact_model_detection_and_default(tmp_path, monkeypatch):
    from src.inference import app
    monkeypatch.setattr(app, 'ROOT', tmp_path)
    assert app.default_model().startswith('Qwen/')
    checkpoint = tmp_path / 'outputs/small-training-stage5'
    checkpoint.mkdir(parents=True)
    (checkpoint / 'config.json').write_text('{"model_type":"gpt2","n_embd":96}')
    assert app.default_model() == str(checkpoint)
    assert app.is_compact_model(str(checkpoint))


def test_default_prefers_completed_newer_stage(tmp_path, monkeypatch):
    from src.inference import app
    monkeypatch.setattr(app, 'ROOT', tmp_path)
    for stage in (5, 6):
        checkpoint = tmp_path / f'outputs/small-training-stage{stage}'
        checkpoint.mkdir(parents=True)
        (checkpoint / 'config.json').write_text('{"model_type":"gpt2","n_embd":96}')
    assert app.default_model().endswith('small-training-stage6')
