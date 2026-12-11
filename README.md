# Dual modal deep learning for piston phase retrieval in coherent beam combining

**Authors:** Riga Nai, Xia Hou*  
**Affiliations:**  
1. Wangzhijiang Innovation Center for Laser, Aerospace Laser Technology and System Department, Shanghai Institute of Optics and Fine Mechanics, Chinese Academy of Sciences, Shanghai 201800, China  
2. Center of Materials Science and Optoelectronics Engineering, University of Chinese Academy of Sciences, Beijing 100049, China  
*Corresponding author: `hou_xia@siom.ac.cn`

---

## Status: Code Coming Soon

The simulation scripts, network implementations, configuration files, and random seeds supporting our manuscript *"Dual modal deep learning for piston phase retrieval in coherent beam combining"* (submitted to *Applied Optics*) are currently being cleaned and organized for release.

**Please note:** Datasets and model checkpoints are not hosted here at this time, but underlying data may be obtained from the corresponding author upon reasonable request. Code and reproducibility configurations will be published in this repository upon publication.

## Overview

We propose a dual modal phase estimator (**BCA ViT**) that pairs a single focal plane intensity frame with the known array phase command via bidirectional cross attention to resolve the conjugate spatial inversion (twin) ambiguity in centrosymmetric 16 element coherent beam combining arrays without additional optical hardware.

## Planned Release Checklist

- [ ] Wave optics 16 element CBC simulation and modified von Kármán atmospheric turbulence phase screen generator
- [ ] PyTorch implementations of BCA ViT and comparison baselines (DM ViT, DM ResNet, ViT, ResNet, MobileNetV3 Small, pix2pix cGAN, and SPGD)
- [ ] Training/evaluation configurations and random seeds
- [ ] Open loop phase retrieval, single step locking, continuous closed loop tracking, unseen turbulence generalization, and command emission mismatch evaluation scripts

## Citation

If you find this work helpful, please cite our upcoming paper (details to be updated upon publication):

```bibtex
@article{Nai2026BCAViT,
  author  = {Riga Nai and Xia Hou},
  title   = {Dual modal deep learning for piston phase retrieval in coherent beam combining},
  journal = {Applied Optics},
  year    = {2026},
  note    = {Under review}
}
```
