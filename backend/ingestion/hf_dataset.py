"""Hugging Face 데이터셋을 고정 리비전으로 내려받아 저장하고, 문항 표로 불러온다."""

import json
from datetime import datetime, timezone
from pathlib import Path


def download_and_save_dataset(
    raw_root: Path, dataset_name: str, dataset_id: str, subset: str, revision: str
):
    """저장된 원본을 불러오거나, 없으면 지정 리비전을 내려받아 저장(EDA 1-2 로직에 중간 저장 실패 확인을 추가)."""
    # datasets가 없는 서비스 실행 환경에서도 이 모듈을 불러올 수 있도록 함수 안에서 불러옴
    from datasets import load_dataset, load_from_disk

    data_dir = raw_root / dataset_name / subset
    source_path = data_dir / f"{dataset_name}_{subset}_{revision[:12]}_source.json"

    # 출처 파일이 있으면 버전을 확인한 뒤 불러옴(출처 파일은 저장이 끝난 뒤에 기록되므로 저장 완료 표시로도 씀)
    if source_path.exists():
        source = json.loads(source_path.read_text(encoding="utf-8"))
        recorded = (source["dataset_id"], source["subset"], source["revision"])
        if recorded != (dataset_id, subset, revision):
            raise ValueError("저장된 데이터의 출처·버전이 현재 설정과 다릅니다.")
        return load_from_disk(str(data_dir)), source

    # 폴더는 있는데 이 리비전의 출처 파일이 없으면 덮어쓰지 않고 중단
    # (다른 리비전이 저장돼 있거나, 이전 저장이 출처 기록 전에 끊긴 경우)
    if data_dir.exists():
        raise FileExistsError(
            f"이 리비전의 출처 파일 없이 데이터 폴더가 있습니다. 폴더를 확인하세요: {data_dir}"
        )

    # 없으면 지정 버전을 내려받아 그대로 저장하고 출처를 UTC 시각과 함께 기록
    dataset = load_dataset(dataset_id, subset, revision=revision)
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(data_dir))
    source = {
        "dataset_id": dataset_id,
        "subset": subset,
        "revision": revision,
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    source_path.write_text(json.dumps(source, ensure_ascii=False, indent=2), encoding="utf-8")
    return dataset, source


def load_rows(raw_root: Path, dataset_name: str, dataset_id: str, subset: str, revision: str):
    """원본분할·원본행번호를 붙인 전체 문항 표와 출처 정보를 반환."""
    import pandas as pd

    dataset, source = download_and_save_dataset(raw_root, dataset_name, dataset_id, subset, revision)
    frames = {split: dataset[split].to_pandas() for split in dataset}
    rows = pd.concat(frames, names=["원본분할", "원본행번호"]).reset_index()
    return rows, source