# RSRC scientific-LLM baseline — model card

- model: glm-5.3-flash
- served_by: Ollama Cloud (https://ollama.com)
- task: zero-shot scientific reasoning over RSRC-EVAL
- eval dataset: data/releases/rsrc-v0.1.0/eval
- items evaluated: 24
- tool_call_validity: None
- tool_action_accuracy: None
- formulation_accuracy: None

## Decision record

- LoRA/QLoRA supervised fine-tuning (Sprint 6 task 3) requires TRL/PEFT and a
  GPU host; neither is available in the current CPU-only environment, so the
  trained baseline is deferred and the zero-shot baseline below is reported.
- The evaluation harness is model-agnostic: point --model-name at any hosted
  open model to reproduce or extend the benchmark.

## Limitations

- Zero-shot prompting only; no gradient updates were applied to the model.
- Metrics are computed only over the bounded item sample recorded above.

## Blocked runs

- 24 request(s) failed; no metrics were fabricated.
- First error: Ollama reported insufficient usage credits (402). Add credits before retrying.

