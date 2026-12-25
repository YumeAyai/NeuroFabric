"""Fault injection in a temporary shader. The installed shader stays unchanged."""
import json
from pathlib import Path
import shutil
import tempfile
from unittest.mock import patch
import torch
import sparse
from lane import RECORDS


def test():
    root=sparse.HERE
    source=(root/"sparse.comp").read_text()
    marker="uint ack=seen==ticket ? seen : 0u;"
    assert source.count(marker)==1
    # Drop the final channel's store on the second event, so the old SSBO
    # entry remains intact including its earlier submission number.
    source=source.replace(marker,marker+"\n        if(ticket==2u && i==50) return;")
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("sparse_gl.c",):
            shutil.copyfile(root/name,Path(tmp)/name)
        (Path(tmp)/"sparse.comp").write_text(source)
        with patch.object(sparse,"HERE",Path(tmp)):
            gpu=sparse.SparseCircuit()
        try:
            st=gpu.new_state()
            assert gpu.read_last(st) is None
            try:
                gpu(torch.zeros(1,49,dtype=torch.long),st.memory)
            except RuntimeError as exc:
                assert exc.args[0]==("GPU execution failed",-5),exc
            else:
                raise AssertionError("stale channel escaped")
            assert not st.memory.valid
            try:
                gpu.read_last(st)
            except ValueError as exc:
                assert "unusable" in str(exc)
            else:
                raise AssertionError("failed register still readable")
            assert gpu.read_last(gpu.new_state()) is None
            report=dict(device=gpu.info,omitted_store=dict(ticket=2,channel=50),
                        error=-5,register_invalidated=True,new_session_clean=True)
            print(report)
            (RECORDS/"stale.json").write_text(json.dumps(report,indent=2)+"\n")
        finally:
            gpu.close()


if __name__=="__main__":
    test()
