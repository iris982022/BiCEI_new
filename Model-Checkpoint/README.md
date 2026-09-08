# 📦 Model checkpoints

[← Repository](../README.md) · [Download release](https://github.com/iris982022/BiCEI_new/releases/tag/v1.0-manuscript)

The four curriculum checkpoints use the two source/status categories, GTEx/normal and TCGA/tumor. **Phase 4 is the final BiCEI model.**

| Checkpoint | Training phase |
| --- | --- |
| [phase1_balanced_best.pt](https://github.com/iris982022/BiCEI_new/releases/download/v1.0-manuscript/phase1_balanced_best.pt) | Balanced denoising |
| [phase2_E_from_A_best.pt](https://github.com/iris982022/BiCEI_new/releases/download/v1.0-manuscript/phase2_E_from_A_best.pt) | Expression from editing |
| [phase3_A_from_E_best.pt](https://github.com/iris982022/BiCEI_new/releases/download/v1.0-manuscript/phase3_A_from_E_best.pt) | Editing from expression |
| [phase4_joint_Alight_best.pt](https://github.com/iris982022/BiCEI_new/releases/download/v1.0-manuscript/phase4_joint_Alight_best.pt) | Joint refinement |

Download the weights into this directory using the filenames listed above.

Weights are hosted as release assets and are not included in the source ZIP. Inference requires compatible feature order, normalization and condition encoding; see the [data guide](../data/README.md).
