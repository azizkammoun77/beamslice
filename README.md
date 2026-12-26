# BeamSlice — Beam-aware slice assurance for 5G

An AI-native O-RAN system that predicts radio links and blockages with deep learning,
and uses those predictions to proactively protect 5G network-slice SLAs.

**Status:** work in progress.

## Main findings so far
- **Second gNB (dual connectivity): prediction is about equal to reacting.** Switching the data path
  10 ms after a measured drop loses one 100 ms window of 96 per seed more than perfect warnings or the
  real predictor in ns-3 (0.11 points in the trace estimate). A second gNB is what removes the
  blockage losses, not the prediction ([docs/phase2-design.md](docs/phase2-design.md) §8.3–8.4).
- **Single gNB: no scheduler action helps** in a deep blockage, even with perfect warnings (§7).
- **Frozen drop predictor**: LightGBM + TCN ensemble ([docs/phase1-model.md](docs/phase1-model.md) §7.27). Final exam on
  an unseen test split of an open-area scene: onset normalized AP 0.122 ± 0.010, well below the canyon's
  0.41 (§7.29).

## Stack
ns-3.48 + 5G-LENA · ns3-ai · PyTorch · PyTorch Geometric · Stable-Baselines3 · Docker
