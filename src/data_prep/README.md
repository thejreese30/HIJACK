# Pretraining annotations

From the HIJACK project root:

```bash
source hijack/bin/activate
python src/data_prep/preprocess_pretrain.py
```

The script traverses `data/alpha_db/scratch/venusx_matched/structures/`,
annotates one `.cif.gz` protein at a time with DSSP, and appends to
`data/alpha_db/pretrain_protein_sequences.jsonl`. Each line preserves
this format:

```json
{"UNIPROT_ID": [{"chain_id": "A", "residue_id": [" ", 1, " "], "amino_acid": "M", "secondary_structure": "H", "rsa": 0.5}]}
```

The residue tuples become JSON arrays. The example shows the original fields;
each residue also contains `ss8`, `ca_xyz`, `plddt`, `ss8_mask`, `rsa_mask`, and
`distance_residue_mask`. Coordinates are C-alpha positions in angstroms. The
eight class indices follow `H B E G I T S C`; raw DSSP codes remain available,
with PPII `P` mapped to coil for `ss8`. RSA uses Wilke/Tien normalization.
Masks require an available target and pLDDT >=70; local confidence does not
establish the reliability of relative domain placement. Missing values are
JSON null, and the sequence is the ordered `amino_acid` fields. Distances are
calculated from coordinates during training rather than saved as full matrices.

When older records lack the new fields, the same script streams them into a
temporary JSONL, reusing their DSSP annotations and reading coordinates and
confidence from the structures. It replaces the original only after the entire
upgrade succeeds. A failed upgrade leaves the original unchanged; restarting
retries that upgrade from the beginning. Only then does normal collection resume.

Re-running skips accessions already in the output. Failed proteins are printed
and retried on later runs. Temporary decompressed files are cleaned up and raw
structures remain unchanged. Invalid existing JSONL causes the script to stop
rather than append to a corrupted file.

Before invoking DSSP, the temporary CIF copy has its CRC64 sequence-checksum
metadata quoted. This avoids a DSSP/libcifpp numeric-parser overflow for values
such as `2E6381999909571F`. The checksum value, atomic coordinates, and compressed
download are unchanged.

Run the collection-loop tests with:

```bash
python -m unittest discover -s tests -v
```

## Source-built DSSP runtime files

For the DSSP 4.6.1 source build, ensure its runtime directory also contains the
following files from the fetched libcifpp source:

```bash
cp .tools/src/dssp/build/_deps/cifpp-src/rsrc/mmcif_ddl.dic \
   .tools/src/dssp/build/_deps/cifpp-src/rsrc/mmcif_ma.dic \
   .tools/dssp/share/libcifpp/
cp .tools/src/dssp/build/_deps/cifpp-src/rsrc/ccd-subset.cif \
   .tools/dssp/share/libcifpp/components.cif
```

The bundled CCD subset defines all 20 standard amino acids, water, and NAG.
Without it, DSSP emits `Unknown compound: ALA` and similar warnings. This is
a small standard-component table, not the full CCD; modified residues outside
this subset require their own definitions. Its SHA-256 in this build is
`a2b4030edd6d9cd883100680a37598aa30a00b4212044c3cad8dd65c1836a810`.
