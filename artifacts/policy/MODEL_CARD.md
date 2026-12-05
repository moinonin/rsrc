# RSRC policy baseline — model card

- model: behavior_cloning_softmax (public state features, numpy)
- feature_version: bc-features-1.0.0
- training_examples: 648
- action_accuracy: behavior_cloning=0.648148, rule=0.853395, majority=0.197531
- invalid_action_rate: 0.0
- discovery_success_rate: 0.574074
- eval dataset: data/releases/rsrc-v0.1.0/eval

## Decision record

- Reinforcement learning on the transitions is out of scope for v0.1 by
  specification; supervised behavior cloning is the strongest supervised
  baseline trainable in a CPU-only environment.
- The rule and majority baselines are reported alongside for calibration.

## Limitations

- The behavior-cloning policy imitates the recorded planner; it does not
  explore beyond the recorded action distribution.

