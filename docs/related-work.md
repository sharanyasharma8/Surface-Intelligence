# Related work and research rationale

## Semantic segmentation architectures

U-Net (Ronneberger, Fischer and Brox, 2015) uses a contracting encoder and an expansive decoder with skip connections to combine contextual information and localization detail. Its original evaluation was in biomedical image segmentation. This project uses the encoder-decoder idea for indoor surface masks, with a ResNet34 feature encoder. The U-Net paper motivates the architecture, but its published results are not directly comparable to this project.

DeepLabv3+ (Chen et al., 2018) extends atrous spatial pyramid pooling with a decoder that refines object boundaries. This project uses the multi-scale context and decoder design with a ResNet50 encoder. Its published benchmark values are not comparisons against the U-Net implementation used here.

## Dataset selection

ADE20K (Zhou et al., CVPR 2017) provides dense scene annotations across many indoor and outdoor scene types. The released A-150 Scene Parsing archive used by this repository contains 20,210 training and 2,000 labelled validation images. The project maps wall and floor to separate foreground classes, other annotated classes to background, and void pixels to ignore index 255. Because ADE20K is not indoor-only, the full validation score is a general-scene wall/floor segmentation result rather than an indoor-only benchmark.

NYU Depth V2 (Silberman et al., ECCV 2012) contains 1,449 densely labelled RGB-D images from 464 indoor scenes. Its class taxonomy contains wall and floor labels, making it a more targeted independent confirmatory dataset. The repository documents a separate scene-aware evaluation protocol for NYU; it has not yet been executed.

## Research questions

1. Does architecture change the segmentation quality of wall and floor regions?
2. Do photometric and geometric augmentations improve robustness under lighting, perspective, clutter and occlusion?
3. Does a mask error materially affect downstream texture placement?
4. What are the model-only latency and memory trade-offs on the same hardware?
5. Do results persist across independent training seeds and on a separate indoor-only dataset?

## Evaluation design

The primary overlap measures are class-wise IoU and Dice. Precision and recall are reported per class. Foreground macro IoU is the unweighted average of wall and floor IoU so that large background regions do not dominate the primary comparison. Per-image and per-scene results expose variation hidden by a global confusion matrix.

Training checkpoints are selected using only the internal validation split carved from the official training partition. The held-out official validation partition is reserved for final evaluation. Paired per-image bootstrap intervals compare model and augmentation differences on the same images. Repeated training seeds capture some training variability, but three seeds do not capture dataset-source uncertainty.

The material experiment holds the source image, planar quadrilateral, texture and blending parameters constant while changing only the surface mask. This isolates the segmentation contribution to the rendered result. It is not a perceptual realism study.

## Scope and limitations

- ADE20K image use is restricted to non-commercial research and educational use. The MIT code license does not override dataset terms.
- NYU Depth V2 access and use conditions must be checked independently before obtaining or redistributing the labelled dataset.
- The three-class remapping collapses all non-wall/floor semantic classes into background.
- A homography assumes one planar surface. It is not 3D room reconstruction.
- Luminance modulation is a simple appearance heuristic, not a physically based material/light model.
- Model-only benchmark timing excludes image decoding, preprocessing, mask refinement and rendering.

## References

1. Ronneberger, O., Fischer, P. and Brox, T. (2015). [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597).
2. Chen, L.-C. et al. (2018). [Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation](https://arxiv.org/abs/1802.02611). ECCV 2018.
3. Zhou, B. et al. (2017). [Scene Parsing through ADE20K Dataset](https://openaccess.thecvf.com/content_cvpr_2017/papers/Zhou_Scene_Parsing_Through_CVPR_2017_paper.pdf). CVPR 2017.
4. Silberman, N. et al. (2012). [Indoor Segmentation and Support Inference from RGBD Images](https://www.microsoft.com/en-us/research/publication/indoor-segmentation-support-inference-rgbd-images/). ECCV 2012.
