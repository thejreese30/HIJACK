# HIJACK

Run all commands from the project root.

## Environment

Requires `uv` and Python 3.12.

```bash
uv venv --python 3.12 hijack
source hijack/bin/activate
uv pip install -r requirements.txt
```

## VENUS-X

```bash
python src/data_prep/download_venusx.py
```

Downloads the selected Hugging Face datasets into `data/venus_x/scratch/`, preserving their train, validation, and test CSVs. `interpro_label` is the integer classification label corresponding to `interpro_id`.

Any later consolidation should preserve **task → split → entries**.

## AlphaFold DB

```bash
python src/data_prep/download_alphafold_venusx.py --limit 100000
```

Downloads structures for eligible VENUS-X training proteins into `data/alpha_db/scratch/venusx_matched/`. The shared identifier is VENUS-X's `uid` / AlphaFold's `uniprotAccession`.

The downloader excludes validation/test accessions across the downloaded datasets, identical held-out full sequences, and explicit held-out InterPro annotations from cross-family (`X`) datasets. It also deduplicates training sequences. **Homology/similarity-based exclusion is not implemented.** Verified downloads are reused when restarting.

## DSSP

Requires Git, CMake, and a modern C++ compiler; on macOS, install Xcode Command Line Tools if needed.

```bash
mkdir -p .tools/src
git clone --branch v4.6.1 --depth 1 \
  https://github.com/PDB-REDO/dssp.git .tools/src/dssp

cmake -S .tools/src/dssp -B .tools/src/dssp/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/.tools/dssp" \
  -DBUILD_TESTING=OFF \
  -DBUILD_PYTHON_MODULE=OFF
cmake --build .tools/src/dssp/build --parallel 2
cmake --install .tools/src/dssp/build

# Include the runtime dictionaries and standard amino-acid definitions.
cp .tools/src/dssp/build/_deps/cifpp-src/rsrc/mmcif_ddl.dic \
   .tools/src/dssp/build/_deps/cifpp-src/rsrc/mmcif_ma.dic \
   .tools/dssp/share/libcifpp/
cp .tools/src/dssp/build/_deps/cifpp-src/rsrc/ccd-subset.cif \
   .tools/dssp/share/libcifpp/components.cif

.tools/dssp/bin/mkdssp --version
```

## Pretraining targets

```bash
python src/data_prep/preprocess_pretrain.py
```

Writes `data/alpha_db/pretrain_protein_sequences.jsonl`: one protein per line, keyed by UniProt accession, containing residue identifiers, amino acids, secondary structure/SS8, RSA, Cα coordinates, pLDDT, and masks using a confidence cutoff of 70.

Existing annotations are upgraded when necessary; complete proteins are skipped on restart. Temporary decompressed structures are removed. Pairwise distance targets are computed from saved coordinates during training.
# HIJACK
