# AI4Bharat INCLUDE dataset notes

Checked: 2026-12-20. This note records only facts visible on public pages; it is not permission to download or use the dataset.

## What is verified

- AI4Bharat describes INCLUDE as an isolated Indian Sign Language recognition dataset and links its dataset download through Zenodo. Its public code repository instructs users to generate keypoints from downloaded train, validation, and test videos. [AI4Bharat INCLUDE documentation](https://github.com/AI4Bharat/sign-language.ai4bharat.org/blob/master/docs/INCLUDE.md), [AI4Bharat INCLUDE repository](https://github.com/AI4Bharat/INCLUDE)
- The official `label_map_include.json` has integer labels from `0` through `262`, so the published label map contains 263 labels. The complete sign list is the map itself; review it with ISL users before selecting any vocabulary. [Official label map](https://github.com/AI4Bharat/INCLUDE/blob/master/label_maps/label_map_include.json)

## UNVERIFIED from the public pages reviewed

- **Dataset license:** UNVERIFIED. The official repository's MIT license applies to its code; the public documentation page links to Zenodo but did not state the dataset's license in the material reviewed. Confirm the license on the download record before use.
- **Dataset size:** UNVERIFIED for the number of video clips and total download size. The official label map verifies 263 labels, but not a clip count or archive size on the reviewed pages.
- **Signer IDs:** UNVERIFIED. The reviewed public pages did not establish whether downloadable clip metadata includes signer identifiers. Inspect the obtained data and preserve signer IDs in `data/MANIFEST.csv`; do not assume file names are sufficient.

## Required manual review before use

1. Open the official Zenodo record linked above and record its current license and citation in the manifest's `license` field.
2. Confirm the archive's video count, label coverage, and whether signer identifiers are supplied.
3. Select vocabulary only after review with ISL users. This repository intentionally leaves `ml/vocab/v1.json` empty.
