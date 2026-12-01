import os
from huggingface_hub import hf_hub_download, snapshot_download
os.environ["HF_HUB_ENABLE_HF_TRANSFER"]="0"
r="Haitao999/things-eeg"
fs=["Preprocessed_data_250Hz_whiten/ViT-B-32_features_train.pt","Preprocessed_data_250Hz_whiten/ViT-B-32_features_test.pt","README.md"]
fs+=[f"Preprocessed_data_250Hz_whiten/sub-{i:02d}/{s}.pt" for i in range(1,11) for s in ("test","train")]
for f in fs:
    p=hf_hub_download(r,f,repo_type="dataset",local_dir="data"); print("EEG",f,os.path.getsize(p)//1e6,flush=True)
for f in ["README.md"]+[f"Preprocessed_data/sub-{i:02d}/{s}.pt" for i in range(1,5) for s in ("test","train")]:
    p=hf_hub_download("Haitao999/things-meg",f,repo_type="dataset",local_dir="data_meg"); print("MEG",f,os.path.getsize(p)//1e6,flush=True)
snapshot_download(r, repo_type="dataset", local_dir="data", allow_patterns=["Image_set/test_images/*/*"])
print("DONE",flush=True)
