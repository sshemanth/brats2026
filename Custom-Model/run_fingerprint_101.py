from nnunetv2.experiment_planning.plan_and_preprocess_api import extract_fingerprint_dataset
from nnunetv2.experiment_planning.dataset_fingerprint.fingerprint_extractor import DatasetFingerprintExtractor

if __name__ == "__main__":
    extract_fingerprint_dataset(
        dataset_id=101,
        fingerprint_extractor_class=DatasetFingerprintExtractor,
        num_processes=4,
        check_dataset_integrity=False,
        clean=True,
        verbose=True,
    )
