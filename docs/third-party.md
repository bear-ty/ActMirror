# Dependencies and distribution boundaries

The [ActMirror license](../LICENSE) covers our own materials. See [third-party notices](../THIRD_PARTY_NOTICES.md) for credits and the terms accompanying FAH. Upstream terms apply independently to software, model definitions, weights, datasets and generated assets. Links below identify sources to review. They convey no permission to redistribute.

| Component | Where to check | Used for |
|---|---|---|
| Python and numerical tools | [Python](https://www.python.org/), [NumPy](https://numpy.org/), [SciPy](https://scipy.org/) | Reader, validation, geometry and optional fitting. |
| Scene and media tools | [Blender](https://www.blender.org/), [OpenCV](https://opencv.org/), [PyAV](https://pyav.org/), [FFmpeg](https://ffmpeg.org/) | Editing, headless replay, image processing and preview encoding. Check the codecs enabled in your build. |
| Tensor and model runtimes | [PyTorch](https://pytorch.org/), [Transformers](https://github.com/huggingface/transformers) | Optional expert inference and differentiable fitting. |
| FAH | [Source](https://github.com/noahcao/FAH), [weights and their terms](https://huggingface.co/noahcao/FAH) | Hand observations and initialization. Check model terms separately from code. |
| SAM 3D Body and MHR | [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body), [DINOv3 model card](https://huggingface.co/facebook/sam-3d-body-dinov3), [MHR](https://github.com/facebookresearch/MHR) | Support files used by FAH. |
| MANO and smplx | [MANO registration and terms](https://mano.is.tue.mpg.de/), [smplx implementation](https://github.com/vchoutas/smplx) | Parametric hands and replay. Obtain your own model access. Review terms before distributing related meshes, parameters or derived files. |
| WiLoR and WiLoR-mini | [WiLoR](https://github.com/rolpotamias/WiLoR), [adapter dependency](https://github.com/warmshao/WiLoR-mini), [weights](https://huggingface.co/warmshao/WiLoR-mini) | Optional hand estimates. |
| SAM 2 | [Source](https://github.com/facebookresearch/sam2), [example converted model](https://huggingface.co/facebook/sam2.1-hiera-small) | Optional box-prompted video segmentation. |

The repository includes ActMirror source, instructions, tests and an authored synthetic example. The example uses procedural geometry and materials, a stylised glove and scripted motion. It contains no captured footage, human model files or externally sourced textures. The preview is also the reference media for this example. No benchmark results or pretrained assets are required to use it.

Before sharing a reconstruction, review consent and rights for its source, likenesses, model-derived outputs, textures, media and evidence. Inspect embedded paths, metadata and any third-party notices. Keep provider-specific access tokens and private logs out of deliveries.
