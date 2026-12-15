---
name: neural-network-development
description: Use when implementing, training, tuning, saving, or loading PyTorch neural networks for tabular network-traffic features
---

# Neural network development

For tabular network-flow/packet features, begin with a modest MLP only after dataset audit and baseline selection.

- Make input feature order explicit and validate the shape/dtype at model boundaries.
- Encode categorical and numeric variables deliberately. Fit all preprocessing on the training partition only.
- Keep architecture, learning rate, batch size, epochs, optimizer, loss, dropout, weight decay, early stopping, and seed in a configuration object or file.
- Use a validation set for checkpoint selection and early stopping. Do not select epochs using the test set.
- Handle class imbalance explicitly (class weights or carefully justified sampling); record the method.
- Monitor train and validation loss/metrics to identify overfitting, underfitting, and unstable training.
- Support CPU fallback and detect CUDA at runtime in Colab.
- Save `state_dict` plus metadata: architecture/config, ordered feature names, label mapping, preprocessing state/version, dataset version/hash, split ID, seed, metrics, code commit, and library versions.
- Loading must check metadata compatibility before inference. Never assume a checkpoint can be applied to arbitrary feature columns.
- Do not claim that a deeper model is better without a controlled comparison.
