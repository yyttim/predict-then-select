# CNN-ViT

`reference_model.py` is the unmodified model released by Saqib Nazir and Ardhendu Behera, at commit `56a42e77bf6a7c5fcbbf8967dc209e2ee8f3d5df`. Their MIT license is in [LICENSE](LICENSE).

For the single-antibody experiment the regression output has eight entries, one per marker. Each cell contributes a loss only for the marker measured on its slide. The source-isolation checkpoint initializes the network, and the final eight-output layer is initialized afresh.

[Original implementation](https://github.com/saqibnaziir/Single-Cell-Phenotyping) · [Paper](https://doi.org/10.1007/978-3-032-31666-0_41)
