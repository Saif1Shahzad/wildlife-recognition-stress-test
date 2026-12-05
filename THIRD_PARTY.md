# Third-party components

- [Gradio](https://github.com/gradio-app/gradio) provides the local web interface. Gradio is distributed under Apache 2.0.
- [OpenCV](https://opencv.org/license/) decodes and annotates video. [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) supplies the optional local H.264 conversion executable. Refer to the FFmpeg binary's licensing for redistribution.
- [Microsoft MegaDetector](https://github.com/microsoft/MegaDetector), [ByteTrack](https://github.com/ifzhang/ByteTrack), and [Supervision](https://github.com/roboflow/supervision) support detection and tracking. MegaDetector license terms vary by weight variant.
- [Google SpeciesNet](https://github.com/google/cameratrapai), [BioCLIP](https://huggingface.co/imageomics/bioclip), and [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) supply pretrained classifiers. Consult the respective model pages for weight terms.
- Footage and annotations come from [SA-FARI](https://huggingface.co/datasets/facebook/SA-FARI), [Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps), and the [KABR-derived Drone Maneuver Test-Clip Library](https://huggingface.co/datasets/imageomics/drone-maneuver-clips). See the [dataset card](docs/dataset_card.md) for details.
