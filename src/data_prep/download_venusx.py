from pathlib import Path 
from huggingface_hub import snapshot_download  

PROJECT_ROOT = Path(__file__).resolve().parents[1] 

DESTINATION = Path(
    "data/venus_x/scratch"
)
# DESTINATION = Path(
#     "/Users/justinreese/Workspace/general_cs_ml/deep_learning/"
#     "HIJACK/data/venus_x/scratch"
# )


DATASETS = [
    "VenusX_Res_Dom_MP50",
    "VenusX_Frag_Dom_MF50",
    "VenusX_Res_Dom_X",
    "VenusX_Res_Evo_X",
] 

def main() : 

    for name in DATASETS:
        output_dir = DESTINATION / name
        print(f"\nDownloading AI4Protein/{name} -> {output_dir}")

        snapshot_download(
            repo_id=f"AI4Protein/{name}",
            repo_type="dataset",
            local_dir=output_dir,
            allow_patterns=["*.csv", "README.md"],
        )

    print("\nAll downloads complete.")


if __name__ == "__main__":
    main()       