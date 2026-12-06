"""12/4 M6 근거의 공시 출처 원문을 OpenDART document.xml로 받는다 (실험, PM).

방식은 reports/20261117_PM10_manual_check/fetch_documents.py와 같다.
- 접수번호(rcept_no)마다 한 번 호출하고, 실패한 호출도 호출 기록(document_calls.jsonl)에 남긴다.
- 응답 ZIP의 SHA-256을 기록하고, 접수번호와 정확히 같은 이름의 XML만 꺼낸다(첨부 문서는 쓰지 않는다).
- 키 오류·한도 초과 같은 DART 상태 코드나 연속 통신 실패에서 멈춘다. 호출 상한을 넘지 않는다.
- 이미 받은 접수번호는 다시 부르지 않는다(이어받기).

접수번호가 같으면 문서도 같다. 정정 공시는 새 접수번호를 받으므로, 12/4 15:30 전에 접수된 판을 그대로 받는다.
원문은 공개 저장소에 올리지 않는다. --store는 Git 제외 폴더(data/interim/...)를 준다. 키 값은 어디에도 쓰지 않는다.

사용 (저장소 루트):
    python -I reports/20261207_PM_m6_body_summary/fetch_documents.py \
        --evidence <근거 JSONL> --store <data/interim/... 폴더> --env-file <.env>
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import time
import zipfile
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree

API = "https://opendart.fss.or.kr/api/document.xml"
MAX_ATTEMPTS = 130          # 111건 + 재시도 여유
STOP_STATUS = {"DART 010", "DART 011", "DART 012", "DART 020", "DART 901"}


def disclosure_receipts(evidence: Path) -> list[str]:
    """근거 JSONL의 공시 출처 접수번호(등장 순서, 중복 제거). url의 rcpNo와 id가 같은지 확인한다."""
    receipts = []
    for line in evidence.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        for source in json.loads(line)["sources"]:
            if source.get("type", "disclosure") == "news":
                continue
            receipt = source["id"]
            match = re.search(r"rcpNo=(\d{14})$", source["url"])
            if not re.fullmatch(r"\d{14}", receipt) or not match or match[1] != receipt:
                raise ValueError(f"접수번호와 url이 맞지 않는다: {receipt} {source['url']}")
            receipts.append(receipt)
    return list(dict.fromkeys(receipts))


class Ledger:
    def __init__(self, path: Path):
        self.path = path

    def log(self, event: str, receipt: str, **fields) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            entry = dict(event=event, receipt=receipt, at=datetime.now().astimezone().isoformat(), **fields)
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def attempts(self) -> int:
        if not self.path.exists():
            return 0
        return sum(json.loads(line)["event"] == "attempt" for line in self.path.read_text(encoding="utf-8").splitlines())


def extract_exact_receipt(zip_path: Path, receipt: str) -> list[str] | None:
    """ZIP에서 {receipt}.xml만 꺼낸다. 성공하면 None, 없으면 ZIP 안 파일 목록."""
    expected = f"{receipt}.xml"
    with zipfile.ZipFile(zip_path) as archive:
        members = [name for name in archive.namelist() if name in {expected, "/" + expected}]
        if len(members) != 1:
            return archive.namelist()
        zip_path.with_name(expected).write_bytes(archive.read(members[0]))
    return None


def download(session, key: str, receipt: str, folder: Path, ledger: Ledger) -> str:
    import requests

    ledger.log("attempt", receipt)
    try:
        response = session.get(API, params={"crtfc_key": key, "rcept_no": receipt}, timeout=(8, 30),
                               allow_redirects=False)
    except requests.RequestException as error:
        result = type(error).__name__
    else:
        result = f"HTTP {response.status_code}"
        if response.ok and zipfile.is_zipfile(io.BytesIO(response.content)):
            zip_path = folder / f"{receipt}.zip"
            zip_path.write_bytes(response.content)
            digest = hashlib.sha256(response.content).hexdigest()
            with zipfile.ZipFile(zip_path) as archive:
                members = archive.namelist()
            missing = extract_exact_receipt(zip_path, receipt)
            if missing is None:
                xml_digest = hashlib.sha256((folder / f"{receipt}.xml").read_bytes()).hexdigest()
                ledger.log("result", receipt, status="saved", zip_sha256=digest, xml_sha256=xml_digest,
                           members=members)
                return "saved"
            result = "ZIP without exact receipt XML"
            ledger.log("result", receipt, status=result, zip_sha256=digest, members=members)
            return result
        if response.ok:
            try:
                status = ElementTree.fromstring(response.content).findtext("status")
            except ElementTree.ParseError:
                status = None
            if status and re.fullmatch(r"\d{3}", status):
                result = f"DART {status}"
    ledger.log("result", receipt, status=result)
    return result


def read_key(env_file: Path | None) -> str:
    key = os.environ.get("OPENDART_API_KEY", "").strip()
    if not key and env_file:
        from dotenv import dotenv_values

        key = (dotenv_values(env_file).get("OPENDART_API_KEY") or "").strip()
    if not key:
        raise SystemExit("OPENDART_API_KEY가 환경 변수나 --env-file에 없다")
    return key


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--evidence", type=Path, required=True)
    ap.add_argument("--store", type=Path, required=True, help="원문 보관 폴더 (Git 제외 경로)")
    ap.add_argument("--env-file", type=Path)
    args = ap.parse_args(argv)

    receipts = disclosure_receipts(args.evidence)
    folder = args.store / "documents"
    folder.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(args.store / "document_calls.jsonl")
    (args.store / "receipts.txt").write_text("\n".join(receipts) + "\n", encoding="utf-8")
    print(f"접수번호 {len(receipts)}건 (입력 {args.evidence})", flush=True)

    import requests

    key = read_key(args.env_file)
    with requests.Session() as session:
        transport_failures = 0
        for receipt in receipts:
            if (folder / f"{receipt}.xml").exists():
                continue
            zip_path = folder / f"{receipt}.zip"
            if zip_path.exists() and extract_exact_receipt(zip_path, receipt) is None:
                print(receipt, "보관된 ZIP에서 꺼냄", flush=True)
                continue
            if ledger.attempts() >= MAX_ATTEMPTS:
                raise SystemExit("호출 상한에 닿았다")
            result = download(session, key, receipt, folder, ledger)
            print(receipt, result, flush=True)
            transport_failures = transport_failures + 1 if result.endswith(("Error", "Timeout")) else 0
            if result in STOP_STATUS or transport_failures == 2:
                break
            time.sleep(0.3)
    saved = sum((folder / f"{r}.xml").exists() for r in receipts)
    print(f"원문 {saved}/{len(receipts)}건, 누적 호출 {ledger.attempts()}회", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
