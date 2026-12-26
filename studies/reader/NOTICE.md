# Sources and usage

The local study software uses the [MIT license](LICENSE). The scripts download and resample separately licensed resources when explicitly requested. CT arrays, training labels, checkpoint weights and generated images are excluded. Keep all study data local. This software and analysis were prepared by AI agents. No endorsement from the referenced authors is implied.

## CT, meshes and annotations

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales. [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data#how-to-cite). Vesuvius Challenge. [Open data](https://github.com/ScrollPrize/open-data) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

The study uses Youssef Nader's [original w058 and w060 surfaces and labels](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317) under CC BY-NC 4.0 and the official [public data catalog](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.min.json). The official annotation sets dated 20260918 are accessed on non-t2 surface canvases. See [label conventions](https://scrollprize.org/data/datasets/ink-labels-README.md) and [Inkbench's exposure notes](https://github.com/inksweep/inkbench/blob/b391e2f94dc5564f9c7abe939f6f4030c15652ac/docs/benchmarks.md). Mapping to the annotated levels follows the [published camera convention](https://github.com/inksweep/inkbench/blob/b391e2f94dc5564f9c7abe939f6f4030c15652ac/src/inkbench/canvasmap.py) and [Thomas–Chicoineau pair coefficients](https://github.com/slchicoineau-creator/tifxyz-canvas-map/blob/21083f2de92c0bedf3081e7843ce84dd48c48e82/results/pair_maps.tsv). Coordinates, level metadata and public object paths are recorded in [cases](cases.json), [input manifest](eligibility/inputs.json) and [depth-order manifest](eligibility/polarity_manifest.json).

## Code and model

- The study uses the [corrected RayGuard v1 code](https://github.com/NicholasWierenga/vesuvius-rayguard/tree/87d7fd9214cfc2f396fa0edd2a9102c53b5ae137). The Gaussian control and simultaneous rollback follow its evidence methods. Upstream source must be supplied separately. We build selected verified blobs without changing the checkout.
- Domenico Russo’s [Reader v3 checkpoint](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46) is marked MIT. The local adapter adapts [scrollread’s nets.py](https://github.com/phantom755/scrollread/blob/f167a1db886796084370361e2ea4011c3ff731ba/scrollread/nets.py). [Reader v3 training configuration](https://github.com/DomRusso2/reader-v3/blob/4a9f1c633d2f30d9b522922ec1cb52c082013183/train_config.json) informs exposure flags.
- The scoring and inference conventions draw on [vctomo-ink](https://github.com/keethesh/vctomo-ink/tree/2ebb4ec429808a4f546ca1aad31b0d3d50d42a61) and [Villa](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection). No published predictions are used.

## Third-party notices

The following notices apply to RayGuard, scrollread, vctomo-ink and Villa. Each uses the same MIT permission and warranty text.

MIT License

Copyright (c) 2026 RayGuard contributors

Copyright (c) 2026 scrollread contributors

Copyright (c) 2026 FLIP contributors

Copyright (c) 2024 Vesuvius Challenge

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
