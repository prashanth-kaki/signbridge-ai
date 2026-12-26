# AI4Bharat INCLUDE dataset notes

## Release and attribution

The [Zenodo video release](https://zenodo.org/records/4010759) lists **CC BY 4.0**, 56.8 GB and 4,292 clips across 263 isolated ISL signs in 15 categories. The authors explain that five clips were added after the paper's count of 4,287. The release lists 3,475 training and 817 test clips. INCLUDE-50 uses 766 training and 192 test clips across categories. Zenodo distributes videos in category archives, with no separate INCLUDE-50 archive listed.

Credit Advaith Sridhar, Rohith Gandhi Ganesan, Pratyush Kumar and Mitesh Khapra, [INCLUDE, ACM Multimedia 2020](https://doi.org/10.1145/3394171.3413528). The [license](https://creativecommons.org/licenses/by/4.0/) permits copying and adaptation. When sharing, retain credit, link to the license and identify changes. Landmark extraction is a transformation. Respect participant privacy as requested in the [publisher's dataset card](https://huggingface.co/datasets/ai4bharat/INCLUDE). Per-clip consent documentation is **UNVERIFIED**.

The [official label map](https://github.com/AI4Bharat/INCLUDE/blob/master/label_maps/label_map_include.json) lists indices 0–262. The recordings come from Chennai. Confirm local usage with ISL users before adding project vocabulary.

## Minimal extraction sample

The smallest listed video archive is [Electronics_2of2.zip](https://zenodo.org/records/4010759/files/Electronics_2of2.zip) at 824,110,880 bytes. Its ZIP directory contains 70 videos and no signer table. The pilot uses only the smallest compressed member, `Electronics/60. Radio/MVI_9120.MP4`, retrieved by HTTP byte range. Its original bytes passed the ZIP entry CRC and length checks. The full archive checksum was not tested. The source label is for traceability only.

Keep this sample and its own manifest under ignored `data/include-pilot/`. Keep the signer field empty. The CSV validator checks field presence only. A value of `UNVERIFIED` records uncertainty and does not establish consent.

## Blocker for signer-independent splits

The [published metadata](https://huggingface.co/datasets/ai4bharat/INCLUDE) provides category, label, video path and INCLUDE-50 membership. It has no signer column. All 70 filenames follow the camera numbering pattern. The sample's accessible MP4 tags supplied no verified signer ID. The [published test paths](https://github.com/AI4Bharat/INCLUDE/blob/master/train_test_paths/include_test.txt) use a .MOV extension for the same stem where the archive contains .MP4. Preserve the original archive path. The separate split link on Zenodo returned HTTP 404.

An authoritative clip-to-signer mapping remains **UNVERIFIED**. Never use camera numbers, visual appearance or split names as signer IDs. To proceed, obtain a documented pseudonymous mapping from the publisher or use consented recordings from at least three known signers. Keep consent records offline. Only place eligible, reviewed clips in the main manifest.
